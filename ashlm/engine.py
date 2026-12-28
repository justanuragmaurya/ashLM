"""Text generation: KV-cached decoding, sampling, many samples per prompt, and the calculator tool.

Used by chat, evals and RL. The flow for one prompt:

1. Prefill: run the whole prompt through the model ONCE (batch 1), filling a KV cache.
2. Copy that cache into `num_samples` rows. Every sample shares the prompt, so there is no reason to
   compute it n times; RL asks for e.g. 16 answers per question, so this saves 15 prompt passes.
3. Decode: every step, each row gets one next token and all rows go through ONE batched forward of
   a single position. Rows stay in lockstep, which is what lets them share the cache's one `pos`.

Tool use: when a row writes <|python_start|> 6*7 <|python_end|>, *our code* runs the calculator and
feeds <|output_start|> 42 <|output_end|> into that row on the next steps instead of sampling. Those
tokens are flagged forced=1, so RL knows the model didn't choose them (and must not be graded on them).
"""

import ast
import math
from collections import deque
from collections.abc import Iterator

import torch

from ashlm.chat import render_prompt
from ashlm.model import KVCache

# ----- the calculator tool -----

_BINARY_OPS = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b,
               ast.Div: lambda a, b: a / b, ast.FloorDiv: lambda a, b: a // b, ast.Mod: lambda a, b: a % b,
               ast.Pow: lambda a, b: a**b}
_MAX_DIGITS = 100  # refuse results longer than this: a model asking for 9**9**9 must not hang the run


def _number(v):
    """Accept only real ints/floats of sane size (bool is an int subclass in Python: reject it)."""
    if type(v) not in (int, float):
        raise ValueError("not a number")
    if (type(v) is float and not math.isfinite(v)) or abs(v) >= 10**_MAX_DIGITS:
        raise ValueError("too big")
    return v


def _eval(node):
    """Evaluate a parsed expression, allowing only a whitelist of node types. Anything else raises."""
    if isinstance(node, ast.Constant):
        return _number(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        v = _eval(node.operand)
        return _number(v if isinstance(node.op, ast.UAdd) else -v)
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        a, b = _eval(node.left), _eval(node.right)
        # Check a power's size *before* computing it: 10**10**8 would otherwise take minutes.
        if isinstance(node.op, ast.Pow) and (abs(b) > 100 or (abs(a) > 1 and b * math.log10(abs(a)) > _MAX_DIGITS)):
            raise ValueError("power too big")
        return _number(_BINARY_OPS[type(node.op)](a, b))
    # The one non-arithmetic form: '<text>'.count('<text>'), for "how many r's in strawberry?".
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "count"
            and isinstance(node.func.value, ast.Constant) and type(node.func.value.value) is str
            and len(node.args) == 1 and not node.keywords
            and isinstance(node.args[0], ast.Constant) and type(node.args[0].value) is str):
        return node.func.value.value.count(node.args[0].value)
    raise ValueError(f"not allowed: {type(node).__name__}")


def calculator(expr: str) -> str | None:
    """Safely evaluate a tiny arithmetic language; None if the expression is invalid or not allowed.

    We never call eval() on model output. Instead we parse it into a syntax tree with `ast` and walk
    it ourselves, so a name, attribute, import, lambda... is simply an unknown node and is refused.
    """
    if len(expr) > 1000:
        return None
    try:
        v = _eval(ast.parse(expr.strip(), mode="eval").body)
    except Exception:  # syntax errors, division by zero, overflow, refused nodes: all just "no result"
        return None
    if type(v) is float:
        if v.is_integer():
            return str(int(v))  # 48/2 -> "24", not "24.0"
        return f"{v:.10g}"  # 10 significant digits: 1/3 -> "0.3333333333", no float noise like 0.1+0.2
    return str(v)


# ----- sampling -----

def sample(logits: torch.Tensor, rng: torch.Generator, temperature: float, top_k: int | None) -> torch.Tensor:
    """(B, V) logits -> (B,) token ids. temperature 0 = greedy; top_k keeps only the k likeliest."""
    if temperature == 0:
        return logits.argmax(dim=-1)
    if top_k is not None and top_k < logits.size(-1):
        values, ids = logits.topk(top_k, dim=-1)
        choice = torch.multinomial(torch.softmax(values / temperature, dim=-1), 1, generator=rng)
        return ids.gather(1, choice).squeeze(1)
    return torch.multinomial(torch.softmax(logits / temperature, dim=-1), 1, generator=rng).squeeze(1)


def _replicate_cache(cache: KVCache, config, n: int) -> KVCache:
    """A batch-1 cache -> an n-row cache holding n copies of it (same length, same position)."""
    big = KVCache(config, batch_size=n, max_len=cache.k.size(2), device=cache.k.device, dtype=cache.k.dtype)
    big.k[:, :, : cache.pos] = cache.k[:, :, : cache.pos]  # the row dim broadcasts 1 -> n
    big.v[:, :, : cache.pos] = cache.v[:, :, : cache.pos]
    big.seqlens.fill_(cache.pos)
    big.pos = cache.pos
    if cache.prev_embedding is not None:  # smear needs the prompt's last embedding in every row
        big.prev_embedding = cache.prev_embedding.expand(n, -1, -1).clone()
    return big


class _Row:
    """One sample's tool-use bookkeeping."""

    def __init__(self):
        self.forced = deque()  # tokens to inject on the next steps (a calculator result)
        self.in_python = False
        self.expr = []  # tokens between <|python_start|> and <|python_end|>
        self.done = False


class Engine:
    def __init__(self, model, tokenizer):
        self.model, self.tokenizer = model, tokenizer
        sid = tokenizer.special_id
        self.python_start, self.python_end = sid("<|python_start|>"), sid("<|python_end|>")
        self.output_start, self.output_end = sid("<|output_start|>"), sid("<|output_end|>")
        self.assistant_end = sid("<|assistant_end|>")
        self.stop_tokens = {self.assistant_end, tokenizer.bos_id}  # bos = "a new document starts": stop too

    def generate(self, prompt_ids: list[int], num_samples: int = 1, max_tokens: int = 256, temperature: float = 1.0,
                 top_k: int | None = None, seed: int | None = None) -> Iterator[tuple[list[int], list[int]]]:
        """Stream (tokens, forced): one new token per row per step, and 1 where it was injected by the tool.

        Contract: a row ends with the step that yields its <|assistant_end|> or <|bos|> (that token is
        included). After that, the row keeps receiving filler (<|assistant_end|>, forced=1) so the batch
        stays aligned; callers ignore a row after its end (generate_batch does this for you). Stops once
        every row has ended, or after max_tokens steps. Same seed -> same samples, given the same
        num_samples (all rows draw from one generator, so a row's sample depends on the batch size).
        """
        assert prompt_ids and num_samples >= 1 and max_tokens >= 1
        model = self.model
        was_training = model.training
        model.eval()
        try:
            with torch.inference_mode():
                yield from self._generate(prompt_ids, num_samples, max_tokens, temperature, top_k, seed)
        finally:  # also runs if the caller stops iterating early
            model.train(was_training)

    def _generate(self, prompt_ids, num_samples, max_tokens, temperature, top_k, seed):
        model, vocab = self.model, self.tokenizer.vocab_size
        device = next(model.parameters()).device
        rng = torch.Generator(device=device)
        if seed is None:
            rng.seed()  # a fresh random seed
        else:
            rng.manual_seed(seed)

        # 1) prefill the prompt once, then 2) copy the cache into num_samples rows
        cache = KVCache(model.config, batch_size=1, max_len=len(prompt_ids) + max_tokens, device=device)
        logits = model(torch.tensor([prompt_ids], device=device), kv_cache=cache)[:, -1]
        if num_samples > 1:
            cache = _replicate_cache(cache, model.config, num_samples)
            logits = logits.repeat(num_samples, 1)

        # 3) decode in lockstep
        rows = [_Row() for _ in range(num_samples)]
        for step in range(max_tokens):
            if step > 0:  # feed last step's tokens (skipped on step 0: prefill already gave the logits)
                logits = model(torch.tensor(tokens, device=device).unsqueeze(1), kv_cache=cache)[:, -1]
            # Never sample ids beyond the tokenizer (the model's vocab may be padded up to a multiple of 64).
            sampled = sample(logits[:, :vocab].float(), rng, temperature, top_k).tolist()
            tokens, forced = [], []
            for row, s in zip(rows, sampled):
                if row.done:
                    tok, f = self.assistant_end, 1
                elif row.forced:
                    tok, f = row.forced.popleft(), 1
                else:
                    tok, f = s, 0
                    self._track_tool(row, tok)
                row.done = row.done or tok in self.stop_tokens
                tokens.append(tok)
                forced.append(f)
            yield tokens, forced
            if all(row.done for row in rows):
                return

    def _track_tool(self, row: _Row, tok: int) -> None:
        """Follow a row's sampled tokens; when a calculator call closes, queue its result for injection."""
        if tok == self.python_start:
            row.in_python, row.expr = True, []
        elif tok == self.python_end and row.in_python:
            row.in_python = False
            result = calculator(self.tokenizer.decode(row.expr))
            if result is not None:  # an invalid call gets no output; the model just carries on
                row.forced.extend([self.output_start, *self.tokenizer.encode(result), self.output_end])
        elif row.in_python:
            row.expr.append(tok)

    def generate_batch(self, prompt_ids: list[int], num_samples: int = 1, max_tokens: int = 256,
                       temperature: float = 1.0, top_k: int | None = None,
                       seed: int | None = None) -> tuple[list[list[int]], list[list[int]]]:
        """All rows at once: (completions, forced masks), each cut right after the row's stop token
        (which is kept). The prompt is not included. A row that hit max_tokens has no stop token."""
        completions = [[] for _ in range(num_samples)]
        masks = [[] for _ in range(num_samples)]
        ended = [False] * num_samples
        for tokens, forced in self.generate(prompt_ids, num_samples, max_tokens, temperature, top_k, seed):
            for i, (tok, f) in enumerate(zip(tokens, forced)):
                if not ended[i]:
                    completions[i].append(tok)
                    masks[i].append(f)
                    ended[i] = tok in self.stop_tokens
        return completions, masks

    def complete(self, messages: list[dict], **kw) -> list[str]:
        """Chat convenience: the assistant's next reply (one string per sample), stop token removed."""
        completions, _ = self.generate_batch(render_prompt(self.tokenizer, messages), **kw)
        return [self.tokenizer.decode(c[:-1] if c and c[-1] in self.stop_tokens else c) for c in completions]

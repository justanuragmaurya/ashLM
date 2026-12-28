"""The chat format: how a conversation becomes tokens, and which tokens the model is graded on.

A conversation is a list of messages:

    [{"role": "system", "content": "Be brief."},             # optional, only first
     {"role": "user", "content": "What is 48 / 2 + 1?"},
     {"role": "assistant", "content": [                        # a plain string, or a list of parts
         {"type": "text", "text": "48 / 2 = "},
         {"type": "python", "text": "48/2"},                   # ashLM calls the calculator...
         {"type": "python_output", "text": "24.0"},            # ...and our code inserts the result
         {"type": "text", "text": "24, plus 1 is 25."}]}]

Rendered (mask: 1 = graded, 0 = only read):

    <|bos|> <|user_start|> What is 48 / 2 + 1? <|user_end|> <|assistant_start|>      mask 0
    48 / 2 =  <|python_start|> 48/2 <|python_end|>                                    mask 1
    <|output_start|> 24.0 <|output_end|>                                              mask 0
    24, plus 1 is 25. <|assistant_end|>                                               mask 1

Why the mask: if we graded the user's words, ashLM would also learn to *write user turns*; if we
graded the calculator output, it would learn to *invent* results instead of waiting for real ones.
<|assistant_start|> is not graded (our code always writes it); <|assistant_end|> IS graded, since
learning when to stop is a large part of what SFT teaches.
"""

import copy


def _merge_system(messages: list[dict]) -> list[dict]:
    """Our format has no system role: fold a leading system message into the first user message."""
    if messages and messages[0]["role"] == "system":
        assert len(messages) > 1 and messages[1]["role"] == "user", "a system message must precede a user message"
        merged = copy.deepcopy(messages[1:])
        merged[0]["content"] = messages[0]["content"] + "\n\n" + merged[0]["content"]
        return merged
    return messages


def render(tokenizer, messages: list[dict], max_tokens: int | None = None) -> tuple[list[int], list[int]]:
    """Conversation -> (token ids, mask). Truncated to max_tokens (long chats are rare, but OOMs aren't fun)."""
    messages = _merge_system(messages)
    special = tokenizer.special_id
    ids, mask = [], []

    def add(tokens, graded: int):
        tokens = [tokens] if isinstance(tokens, int) else tokens
        ids.extend(tokens)
        mask.extend([graded] * len(tokens))

    add(tokenizer.bos_id, 0)
    for i, message in enumerate(messages):
        expected = "user" if i % 2 == 0 else "assistant"
        assert message["role"] == expected, f"message {i} is from {message['role']}, expected {expected}"
        content = message["content"]
        if message["role"] == "user":
            assert isinstance(content, str), "user messages are plain strings"
            add(special("<|user_start|>"), 0)
            add(tokenizer.encode(content), 0)
            add(special("<|user_end|>"), 0)
            continue
        add(special("<|assistant_start|>"), 0)
        parts = [{"type": "text", "text": content}] if isinstance(content, str) else content
        for part in parts:
            text_ids = tokenizer.encode(part["text"])
            if part["type"] == "text":
                add(text_ids, 1)
            elif part["type"] == "python":
                add(special("<|python_start|>"), 1)
                add(text_ids, 1)
                add(special("<|python_end|>"), 1)
            elif part["type"] == "python_output":  # comes from our calculator at run time: never graded
                add(special("<|output_start|>"), 0)
                add(text_ids, 0)
                add(special("<|output_end|>"), 0)
            else:
                raise ValueError(f"unknown part type {part['type']!r}")
        add(special("<|assistant_end|>"), 1)

    if max_tokens is not None:
        ids, mask = ids[:max_tokens], mask[:max_tokens]
    return ids, mask


def render_prompt(tokenizer, messages: list[dict]) -> list[int]:
    """Tokens that ask ashLM for its next reply: the conversation so far, then <|assistant_start|>.

    If the conversation ends with an assistant message (e.g. a dataset example with its reference
    answer), that answer is dropped: this is how evals and RL pose a question.
    """
    if messages and messages[-1]["role"] == "assistant":
        messages = messages[:-1]
    ids, _ = render(tokenizer, messages)
    return ids + [tokenizer.special_id("<|assistant_start|>")]


def show(tokenizer, ids: list[int], mask: list[int]) -> str:
    """Debug view: graded tokens in green, read-only tokens in red, separated by |."""
    green, red, reset = "\033[92m", "\033[91m", "\033[0m"
    return "|".join(f"{green if m else red}{tokenizer.decode([t])}{reset}" for t, m in zip(ids, mask))

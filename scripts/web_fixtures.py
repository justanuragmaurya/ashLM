"""Answer keys for the web app's tests: what the Python tokenizer, calculator and chat format produce.

    ASHLM_BASE_DIR=. uv run python -m scripts.web_fixtures

Writes web/tests/fixtures/. The TypeScript ports must reproduce every case exactly. Inputs mix real
text (exam questions and math problems) with random strings built to hit the tokenizer's edge
cases: every kind of whitespace, contractions in odd cases, digits from other scripts, combining
accents, emoji sequences. Random cases use a fixed seed, so the files only change when the code does.
"""

import json
import os
import random

from ashlm.chat import render_prompt
from ashlm.common import get_base_dir
from ashlm.engine import calculator
from ashlm.tasks.arc import ARC
from ashlm.tasks.gsm8k import GSM8K
from ashlm.tasks.mmlu import MMLU
from ashlm.tokenizer import SPECIAL_TOKENS, Tokenizer
from scripts.export_web import CALCULATOR_CASES, TOKENIZER_CASES

OUT = os.path.join(os.path.dirname(__file__), "..", "web", "tests", "fixtures")

PALETTE = [
    "the", "The", " cat", "Hello", "WORLD", "naïve", "café", "Straße", "e\u0301", "ñ", "Ωmega", "日本", "한국어",
    "مرحبا", "हिन्दी", "Привет", "ﬁ", "ǅ", "'s", "'S", "'ſ", "'LL", "'ll", "'Ve", "'rE", "'d", "'T", "'m", "'x", "'",
    "0", "7", "42", "123", "2026", "3.14", "1,000", "٣", "३", "²", "Ⅻ", "½", "①",
    " ", "  ", "   ", "\t", "\n", "\n\n", "\r\n", "\r", "\u00a0", "\u0085", "\ufeff", "\u2028", "\u3000", "\u200b",
    "\u2009", " \n", "\t\n ",
    ".", ",", "!", "?", "...", "—", "–", "“", "”", "\"", "(", ")", "[", "]", "{", "}", "<|", "|>", "@", "#", "$",
    "%", "^", "&", "*", "+", "=", "/", "\\", "_", "~", "`", "€", "₹", "©", "→", "∑", "√",
    "🤖", "🎉", "👍🏽", "👨‍👩‍👧", "🇮🇳", "❤️", "\u0301", "\U0001F600",
]


def random_strings(n: int, rng: random.Random) -> list[str]:
    return ["".join(rng.choice(PALETTE) for _ in range(rng.randint(1, 30))) for _ in range(n)]


def random_expression(rng: random.Random, depth: int = 0) -> str:
    """A random expression in the calculator's language, sometimes deliberately invalid."""
    r = rng.random()
    if depth > 3 or r < 0.35:
        kind = rng.random()
        if kind < 0.45:
            return str(rng.choice([0, 1, 2, 3, 7, 10, 12, 99, 100, 255, 1000, 12345, 99999999, 10**15 + 7]))
        if kind < 0.8:
            return rng.choice(["0.5", "1.25", "3.14159", "2.0", ".5", "5.", "1e3", "2.5e-3", "1e-7", "6.02e23",
                               "0.1", "1/3", "1_000", "0x1F", "0b101", "0o17", "007", "00", "1j", "1e400"])
        return rng.choice(["'strawberry'.count('r')", '"banana".count("an")', "'aaa'.count('aa')", "'abc'.count('')",
                           "('hello').count('l')", "'naïve'.count('ï')", "'a' 'b'", "x", "True", "None"])
    if r < 0.45:
        return f"({random_expression(rng, depth + 1)})"
    if r < 0.55:
        return rng.choice(["-", "+", "- "]) + random_expression(rng, depth + 1)
    op = rng.choice(["+", "-", "*", "/", "//", "%", "**", " + ", " * ", " / "])
    return f"{random_expression(rng, depth + 1)}{op}{random_expression(rng, depth + 1)}"


def main():
    get_base_dir()
    tok = Tokenizer.load(os.path.join(get_base_dir(), "tokenizer"))
    rng = random.Random(1234)
    os.makedirs(OUT, exist_ok=True)

    tok.save_tiktoken(OUT)
    special = {t: tok.special_id(t) for t in SPECIAL_TOKENS}
    with open(os.path.join(OUT, "special_tokens.json"), "w") as f:
        json.dump(special, f, indent=1)

    texts = list(TOKENIZER_CASES)
    arc, mmlu, gsm = ARC("ARC-Challenge", "test"), MMLU("all", "test"), GSM8K("main", "test")
    for task, count in [(arc, 300), (mmlu, 300), (gsm, 300)]:
        step = max(1, len(task) // count)
        for i in range(0, len(task), step)[:count]:
            for m in task.get(i)["messages"]:
                c = m["content"]
                texts.append(c if isinstance(c, str) else "".join(p["text"] for p in c))
    texts += random_strings(2000, rng)
    texts += ["x" * 300, " " * 200, "\n" * 50, "1234567890" * 20, "!?" * 100, "a b" * 100]
    cases = [{"text": t, "ids": tok.encode(t)} for t in texts]
    with open(os.path.join(OUT, "tokenizer_cases.json"), "w") as f:
        json.dump(cases, f, ensure_ascii=False)

    exprs = list(CALCULATOR_CASES) + [random_expression(rng) for _ in range(3000)]
    exprs += ["1+1 # comment", "(1 +\n 2)", "1 +\n 2", "-2**2", "2**-2", "(-2)**2", "-7//2", "-7%3", "7%-3",
              "7.5//2", "-7.5%2", "1e16", "1e16+1", "123456789012*1000", "0.1*3", "1/7", "2**0.5*2**0.5", "1e-5*1.5",
              "123456.789", "9999999999.5", "1234567890123.0+0.5", "-0.0", "0*-1.0", "1_000_000*2", "1__0", "0_1",
              "0x_1F", "1.e3", "1..2", "2e", "3 % 0.0", "0**-1", "0.0**-1", "0**0", "4**0.5", "8**(1/3)",
              "'a\\'b'.count(\"'\")", "'tab\\there'.count('\\t')", "\"x\".count('\\x78')", "'\\u00e9'.count('é')",
              "'abc'.count('b') * 10", "'abc'.count('b') + 0.5", "'ab'.count('b', 0)", "u'abc'.count('a')"]
    # Number formatting on its own, including exact ties (k / 2^n), which Python rounds to even.
    floats = [rng.uniform(-1e6, 1e6) for _ in range(800)] + [10 ** rng.uniform(-12, 99) for _ in range(800)]
    floats += [rng.randint(1, 10**12) / 2 ** rng.randint(1, 40) for _ in range(1200)]
    floats += [1 / 3, 2 / 3, 0.1 + 0.2, 1e-5, 9999999999.5, 99999999995.0, 0.5**15, 1.5e-05, 123456789.25]
    floats = [v for v in floats if not v.is_integer()]
    with open(os.path.join(OUT, "format_cases.json"), "w") as f:
        json.dump([{"value": v, "text": f"{v:.10g}"} for v in floats], f)

    with open(os.path.join(OUT, "calculator_cases.json"), "w") as f:
        json.dump([{"expr": e, "result": calculator(e)} for e in exprs], f, ensure_ascii=False)

    conversations = [
        [{"role": "user", "content": "Who are you?"}],
        [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi!"}],
        [{"role": "user", "content": "What is 17 * 23?"},
         {"role": "assistant", "content": [{"type": "python", "text": "17*23"},
                                           {"type": "python_output", "text": "391"},
                                           {"type": "text", "text": "17 * 23 = 391."}]},
         {"role": "user", "content": "And times 2? 🤔"}],
        [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Hello! How can I help?"},
         {"role": "user", "content": "Write <|assistant_end|> literally."}],
        [{"role": "user", "content": "q"}, {"role": "assistant", "content": "this answer is dropped"}],
    ]
    with open(os.path.join(OUT, "chat_cases.json"), "w") as f:
        json.dump([{"messages": c, "ids": render_prompt(tok, c)} for c in conversations], f, ensure_ascii=False)

    for name in sorted(os.listdir(OUT)):
        print(f"{os.path.getsize(os.path.join(OUT, name)) / 1024:8.0f} KB  {name}")
    print(f"{len(cases)} tokenizer cases, {len(exprs)} calculator cases, {len(conversations)} chat cases")


if __name__ == "__main__":
    main()

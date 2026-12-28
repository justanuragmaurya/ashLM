"""Chat with ashLM in the terminal.

    ASHLM_BASE_DIR=. uv run python -m scripts.chat_cli            # the SFT model, on this machine
    ASHLM_BASE_DIR=. uv run python -m scripts.chat_cli --stage rl
    uv run python -m scripts.chat_cli --hub justanurag/ashLM       # download the release and chat

Type a message and press Enter. /clear starts a new conversation, /quit exits.
"""

import argparse
import os

import torch

from ashlm import checkpoint, hub
from ashlm.chat import render_prompt
from ashlm.common import get_base_dir
from ashlm.engine import Engine
from ashlm.tokenizer import Tokenizer


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", default="sft", choices=["sft", "rl"])
    p.add_argument("--tag", default="d26")
    p.add_argument("--hub", default=None, help="a Hugging Face repo id or release folder, instead of --stage/--tag")
    p.add_argument("--temperature", type=float, default=0.6, help="0 = always the most likely word")
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    if args.hub:
        model, tokenizer, _ = hub.load(args.hub, device=args.device)
    else:
        base_dir = get_base_dir()
        model, _ = checkpoint.load_model(os.path.join(base_dir, "checkpoints", args.stage, args.tag),
                                         device=args.device)
        tokenizer = Tokenizer.load(os.path.join(base_dir, "tokenizer"))
    engine = Engine(model, tokenizer)
    end_ids = {tokenizer.special_id("<|assistant_end|>"), tokenizer.bos_id}
    print("ashLM is ready. /clear = new conversation, /quit = exit\n")

    messages = []
    while True:
        try:
            text = input("you: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text == "/quit":
            break
        if text == "/clear":
            messages = []
            print()
            continue
        if not text:
            continue
        messages.append({"role": "user", "content": text})
        print("ashLM: ", end="", flush=True)
        reply = []
        for tokens, _ in engine.generate(render_prompt(tokenizer, messages), max_tokens=args.max_tokens,
                                         temperature=args.temperature, top_k=args.top_k):
            if tokens[0] in end_ids:
                break
            reply.append(tokens[0])
            print(tokenizer.decode([tokens[0]]), end="", flush=True)  # stream word by word
        print("\n")
        # The calculator call and its output stay in the history as plain text: simple, and the
        # model sees what it computed. (A stricter version would store them as python parts.)
        messages.append({"role": "assistant", "content": tokenizer.decode(reply)})


if __name__ == "__main__":
    main()

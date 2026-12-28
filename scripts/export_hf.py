"""Turn a training checkpoint into a Hugging Face release folder (see ashlm/hub.py).

    ASHLM_BASE_DIR=. uv run python -m scripts.export_hf --stage rl --tag d26 --out hf_export/ashLM \
        --card docs/hf/ashLM.md
    uv run hf upload justanurag/ashLM hf_export/ashLM .
"""

import argparse
import os

from ashlm import hub
from ashlm.common import get_base_dir


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", required=True, choices=["base", "sft", "rl"])
    p.add_argument("--tag", required=True)
    p.add_argument("--step", type=int, default=None, help="default: the newest checkpoint")
    p.add_argument("--out", required=True, help="folder to write the release into")
    p.add_argument("--card", default=None, help="markdown file to use as the repo's README (model card)")
    args = p.parse_args()

    base_dir = get_base_dir()
    out = hub.export(os.path.join(base_dir, "checkpoints", args.stage, args.tag),
                     os.path.join(base_dir, "tokenizer"), args.out, step=args.step, card=args.card)
    for name in sorted(os.listdir(out)):
        print(f"{os.path.getsize(os.path.join(out, name)) / 1e9:8.3f} GB  {os.path.join(out, name)}")


if __name__ == "__main__":
    main()

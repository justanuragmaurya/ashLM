# ashLM

A small language model trained from scratch by Anurag ([@oganuragmaurya](https://x.com/oganuragmaurya)):
pretraining → supervised fine-tuning → reinforcement learning, on a single 8×H100 node.

Status: work in progress (December 2026).

## The model

| | |
|---|---|
| Layers × width | 26 × 1664 (13 heads of 128) |
| Vocab / context | 32,768 tokens / 2,048 |
| Parameters | ~918M in matrices (the compute cost), ~1.68B including lookup tables |
| Architecture | Pre-norm transformer: RoPE, QK-norm, ReLU² MLP, sliding-window attention, value embeddings, residual lambdas, untied embeddings, logit soft-cap |
| Optimizer | Muon (matrices) + AdamW (embeddings) |
| Precision | bf16 |

## The pipeline

| Stage | Data | Goal |
|---|---|---|
| Tokenizer | ClimbMix sample (~2B chars) | 32K-token BPE vocabulary |
| Pretraining | NVIDIA ClimbMix | Language and knowledge |
| SFT | SmolTalk, MMLU aux-train, GSM8K, identity conversations | Chat format, tool use, being ashLM |
| RL | GSM8K with a calculator tool | Getting math answers right |

## Layout

```
ashlm/         the library: tokenizer, data, model, optimizer, training utilities
scripts/       one entry point per stage, runnable with plain `torchrun`
tests/         small CPU tests
modal_app.py   the only file that knows about Modal (cloud launcher)
```

The training code has no cloud-specific parts: any machine with GPUs can run the same
`torchrun` commands. All data and checkpoints go under `ASHLM_BASE_DIR`
(default `~/.cache/ashlm`).

## Running

Locally (tests, tiny CPU runs):

```bash
uv sync
uv run pytest -q tests/
```

On any 8-GPU Linux machine (set `ASHLM_BASE_DIR` to a big disk):

```bash
python -m scripts.download_data -n 230
python -m scripts.train_tokenizer
torchrun --standalone --nproc_per_node=8 -m scripts.pretrain --depth 26 --run d26
python -m scripts.sft --prepare-only
torchrun --standalone --nproc_per_node=8 -m scripts.sft --run sft
torchrun --standalone --nproc_per_node=8 -m scripts.chat_eval --stage sft --tag d26
```

On Modal (`modal_app.py` wraps the same commands; needs a Modal secret named `wandb`):

```bash
uv run --with modal modal run modal_app.py::download_data --num-shards 230
uv run --with modal modal run modal_app.py::train_tokenizer
uv run --with modal modal run --detach modal_app.py::pretrain --args "--depth 26 --run d26"
uv run --with modal modal run modal_app.py::prepare_sft
uv run --with modal modal run --detach modal_app.py::sft
uv run --with modal modal run modal_app.py::chat_eval
```

Re-running the pretrain command resumes from the newest complete checkpoint.

Chat with a downloaded model on your own machine (`checkpoints/sft/d26` and `tokenizer/` in this folder):

```bash
ASHLM_BASE_DIR=. uv run python -m scripts.chat_cli
```

## Run records (no W&B needed)

Every run keeps its own plain-file record in `$ASHLM_BASE_DIR/runs/base/<tag>/`:
`config.json` (every setting and derived number), `metrics.jsonl` (one line per step, eval,
sample and checkpoint) and `train.log`. Each Modal job also writes its complete raw output to
`$ASHLM_BASE_DIR/logs/`. To pull a run to your machine and chart it:

```bash
uv run --with modal modal volume get ashlm ashlm/runs/base/d26 runs/base/
uv run --with modal modal volume get ashlm ashlm/logs runs/
uv run python -m scripts.plot_run runs/base/d26    # writes loss.png and overview.png
```

## Acknowledgements

Written from scratch, using Andrej Karpathy's [nanochat](https://github.com/karpathy/nanochat)
as the reference design and for its tuned hyperparameters.

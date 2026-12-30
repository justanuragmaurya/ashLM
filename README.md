# ashLM

A small language model trained from scratch by Anurag ([@oganuragmaurya](https://x.com/oganuragmaurya)):
pretraining → supervised fine-tuning → reinforcement learning, on a single 8-GPU node (Modal ran it on H100s and H200s).

Trained in December 2026 for about $160 of cloud GPU time. The final model is the RL checkpoint.

**Try it in your browser:** https://llm.anuragmaurya.com runs the final model on your own GPU with
WebGPU (desktop Chrome, Edge or Safari). The weights download once (3.4 GB) and stay on your device;
nothing you type leaves it. The app is in [`web/`](web/).

**Models on Hugging Face:** [justanurag/ashLM](https://huggingface.co/justanurag/ashLM) (final, after RL) ·
[justanurag/ashLM-sft](https://huggingface.co/justanurag/ashLM-sft) (instruct) ·
[justanurag/ashLM-base](https://huggingface.co/justanurag/ashLM-base) (pretrained only)

```bash
uv sync
uv run python -m scripts.chat_cli --hub justanurag/ashLM   # downloads the final model and chats
```

## Results

Full test sets, greedy decoding (the model always picks its most likely word):

| Test | What it checks | After SFT | **Final (after RL)** |
|---|---|---|---|
| GSM8K (1,319 problems) | grade-school word problems, with a calculator | 13.9% | **17.4%** |
| ARC-Easy | multiple-choice science questions | 65.6% | 65.9% |
| ARC-Challenge | harder science questions | 53.2% | 53.2% |
| MMLU | multiple choice across 57 subjects | 37.6% | 37.8% |
| Spelling bee | "how many r's in strawberry", via the calculator | 98.4% | 98.6% |
| Arithmetic | "what is 17 * 23", via the calculator | 99.8% | 99.9% |

RL lifted GSM8K by 3.5 points (about 46 more problems solved) and left everything else
where it was. On the multiple-choice tests random guessing scores 25%.

### Compared with similar models

![ashLM vs GPT-2 XL, TinyLlama and LLaMA-1 7B on MMLU, GSM8K and ARC-Challenge](docs/benchmarks.png)

The other models' scores are their published numbers, so test setups differ (the setting is under
each score). ashLM was tested zero-shot in chat format, its GSM8K score uses its calculator tool, and
its fine-tuning included the ARC and MMLU training sets, which likely helps it on those two tests.
Sources: GPT-2 XL and TinyLlama from the
[Open LLM Leaderboard v1](https://huggingface.co/datasets/open-llm-leaderboard-old/results);
LLaMA-1 from its [paper](https://arxiv.org/abs/2302.13971). The image is made from
[`docs/linkedin/benchmarks.html`](docs/linkedin/benchmarks.html).

### Pretraining

![Pretraining loss](docs/pretrain_loss.png)

7,007 steps of about 1M tokens each (7.35B tokens, ~8 per parameter) in 181 minutes on 8×H200,
at ~51% of the GPUs' peak speed. Final validation loss: 0.699 bits per byte.

### Fine-tuning

- **SFT:** 470 steps (12 minutes) on about 925K conversations: everyday chat, multiple-choice
  exams, math with a calculator, spelling, arithmetic and conversations about who ashLM is.
- **Identity touch-up:** the model forgot its name late in SFT (only 12 of 28 answers to
  "who are you?" said ashLM or Anurag). A 46-step pass that repeated the identity data 4× brought
  that to 26 of 28.

### Reinforcement learning

The model answers each GSM8K training problem 16 times; answers that reach the right number
are made more likely and wrong ones less likely (a simplified GRPO: reward minus the group
mean, one update per batch, no KL penalty).

- **First attempt collapsed.** Reward rose from 0.57 to ~0.8 by step 40, then fell to 0.05 by step 75.
  The suspected cause: Adam moves every parameter by about its full learning rate each step,
  even when the gradient is mostly noise, so the embeddings and the few global scaling
  parameters drifted away from where pretraining left them.
- **Second attempt:** Adam's parameters frozen (only Muon's weight matrices learn), learning rate
  cut to 2% of pretraining's, GSM8K checked every 50 steps with only improvements kept, and an
  automatic stop if reward halves. It held steady to about step 170 before collapsing too;
  the auto-stop ended it at step 197. The kept model is step 100.

| RL step | 0 | 50 | **100** | 150 | 197 |
|---|---|---|---|---|---|
| GSM8K, 200 test problems | 14.5% | 16.5% | **17.0%** | 15.0% | 5.5% |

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
| SFT | SmolTalk, MMLU aux-train, GSM8K, ARC, identity, spelling and arithmetic tasks | Chat format, tool use, being ashLM |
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
torchrun --standalone --nproc_per_node=8 -m scripts.sft --source-stage sft --source-tag d26 \
    --model-tag d26-id --smoltalk-limit 10000 --mmlu-epochs 1 --mmlu-limit 5000 --gsm8k-epochs 1 \
    --identity-epochs 4 --arithmetic-size 5000 --spelling-size 3000 --spelling-bee-size 5000 \
    --total-batch-size 262144 --init-lr-frac 0.3 --eval-every 25 --run sft-identity
torchrun --standalone --nproc_per_node=8 -m scripts.rl --run rl --time-limit-minutes 60
torchrun --standalone --nproc_per_node=8 -m scripts.chat_eval --stage rl --tag d26
```

On Modal (`modal_app.py` wraps the same commands; needs a Modal secret named `wandb`):

```bash
uv run --with modal modal run modal_app.py::download_data --num-shards 230
uv run --with modal modal run modal_app.py::train_tokenizer
uv run --with modal modal run --detach modal_app.py::pretrain --args "--depth 26 --run d26"
uv run --with modal modal run modal_app.py::prepare_sft
uv run --with modal modal run --detach modal_app.py::sft
uv run --with modal modal run --detach modal_app.py::rl --args "--run rl --time-limit-minutes 60"
uv run --with modal modal run modal_app.py::chat_eval --args "--stage rl --tag d26"
```

Re-running the pretrain command resumes from the newest complete checkpoint.

Chat with a downloaded model on your own machine (`checkpoints/rl/d26` and `tokenizer/` in this folder):

```bash
uv run --with modal modal volume get ashlm ashlm/checkpoints/rl/d26 checkpoints/rl/
uv run --with modal modal volume get ashlm ashlm/tokenizer .
ASHLM_BASE_DIR=. uv run python -m scripts.chat_cli --stage rl --tag d26
```

## Publishing to Hugging Face

`scripts/export_hf.py` turns a checkpoint into a release folder: `model.safetensors` (loading it
can never run code, unlike a `.pt` pickle), `config.json` and `tokenizer.tiktoken` (the vocabulary
as plain text). `ashlm/hub.py` loads such a folder or Hub repo back. The model cards are in `docs/hf/`.

```bash
ASHLM_BASE_DIR=. uv run python -m scripts.export_hf --stage rl --tag d26 --out hf_export/ashLM --card docs/hf/ashLM.md
uv run hf upload justanurag/ashLM hf_export/ashLM .
```

## Run records (no W&B needed)

Every run keeps its own plain-file record in `$ASHLM_BASE_DIR/runs/<stage>/<tag>/`:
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

## License

Apache 2.0 (see `LICENSE`), for the code and the released models.

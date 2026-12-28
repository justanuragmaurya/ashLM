---
license: apache-2.0
language:
- en
pipeline_tag: text-generation
tags:
- from-scratch
- muon
- grpo
- reinforcement-learning
- tool-use
datasets:
- karpathy/climbmix-400b-shuffle
- HuggingFaceTB/smol-smoltalk
- cais/mmlu
- openai/gsm8k
- allenai/ai2_arc
base_model: justanurag/ashLM-sft
---

# ashLM

A small chat model trained **from scratch** by Anurag ([@oganuragmaurya](https://x.com/oganuragmaurya)):
pretraining, then supervised fine-tuning, then reinforcement learning on grade-school math.
It cost about $160 of cloud GPU time on one 8-GPU node. Code: https://github.com/justanuragmaurya/ashLM

This repo is the **final model** (after RL). Also available:
[ashLM-sft](https://huggingface.co/justanurag/ashLM-sft) (the instruct model before RL) and
[ashLM-base](https://huggingface.co/justanurag/ashLM-base) (pretrained only, no chat).

## Results

Full test sets, greedy decoding:

| Test | ashLM-sft | **ashLM (this model)** |
|---|---|---|
| GSM8K (1,319 math word problems, with a calculator) | 13.9% | **17.4%** |
| ARC-Easy | 65.6% | 65.9% |
| ARC-Challenge | 53.2% | 53.2% |
| MMLU | 37.6% | 37.8% |
| Spelling bee ("how many r's in strawberry") | 98.4% | 98.6% |
| Arithmetic ("what is 17 * 23") | 99.8% | 99.9% |

Random guessing scores 25% on ARC and MMLU. Asked who it is, the model names itself ashLM,
made by Anurag, in 26 of 28 sampled answers.

## Use it

The architecture is ashLM's own, so it runs with the project's code, not `transformers`:

```bash
git clone https://github.com/justanuragmaurya/ashLM && cd ashLM
uv sync
uv run python -m scripts.chat_cli --hub justanurag/ashLM     # chat in the terminal
```

```python
from ashlm import hub
from ashlm.engine import Engine

model, tokenizer, config = hub.load("justanurag/ashLM", device="cuda")  # or "cpu"
engine = Engine(model, tokenizer)  # runs the calculator tool when the model calls it
print(engine.complete([{"role": "user", "content": "What is 17 * 23?"}],
                      max_tokens=256, temperature=0)[0])
```

On a Linux GPU it uses FlashAttention-3; elsewhere (Mac, CPU) it falls back to PyTorch attention.

## In the browser

The `web/` folder holds a browser build of this model for WebGPU: the same weights as 16-bit
(bfloat16) tables in 43 files of up to ~104 MB, plus `manifest.json` (where every tensor lives,
with SHA-256 checksums) and `tokenizer.tiktoken`. `reference.json` holds PyTorch's outputs for
fixed inputs, which the browser engine reproduces. The chat app that runs it is in
[`web/`](https://github.com/justanuragmaurya/ashLM/tree/main/web) of the GitHub repo.

## Model

| | |
|---|---|
| Layers × width | 26 × 1664 (13 heads of 128) |
| Parameters | ~918M in weight matrices, 1.68B including embedding tables |
| Vocabulary / context | 32,768 tokens (own BPE tokenizer) / 2,048 tokens |
| Architecture | Pre-norm transformer: RoPE, QK-norm, ReLU² MLP, sliding-window attention (3 short layers of 512 tokens, then 1 full), value embeddings, residual lambdas, untied embeddings, logit soft-cap |
| Files | `model.safetensors` (exact training dtypes: fp32 matrices, bf16 embeddings), `config.json`, `tokenizer.tiktoken`; `web/` for browsers |

## Training

1. **Pretraining:** 7.35B tokens of [ClimbMix](https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle)
   (~8 tokens per parameter), 7,007 steps in 181 minutes on 8×H200, Muon + AdamW. Final validation
   loss 0.699 bits per byte.
2. **SFT:** about 925K conversations: SmolTalk (everyday chat), MMLU auxiliary train and ARC
   (multiple choice), GSM8K (math with a calculator tool), synthetic spelling and arithmetic tasks, and
   conversations about who ashLM is. A short second pass restored the model's identity, which had faded.
3. **RL:** a simplified GRPO on GSM8K. Each problem is answered 16 times; answers that reach the
   right number are made more likely. Only the weight matrices were trained (embeddings and scalars
   frozen) at a low learning rate, keeping the best checkpoint by GSM8K score: step 100 of 197.

## Limitations

- It is a small model: it often gets facts and reasoning wrong and makes things up confidently.
- English only, 2,048-token context.
- No safety or refusal training. Do not use it where a harmful answer could cause harm.
- The calculator tool only does arithmetic and letter counting.

## License

Apache 2.0. Training data: ClimbMix (MIT), SmolTalk (Apache 2.0), MMLU (MIT), GSM8K (MIT), ARC (CC BY-SA 4.0).
The design follows Andrej Karpathy's [nanochat](https://github.com/karpathy/nanochat); the code was written from scratch.

---
license: apache-2.0
language:
- en
pipeline_tag: text-generation
tags:
- from-scratch
- muon
- base-model
datasets:
- karpathy/climbmix-400b-shuffle
---

# ashLM-base

The **pretrained base model** of ashLM, a small language model trained from scratch by Anurag
([@oganuragmaurya](https://x.com/oganuragmaurya)). It continues text; it has not been taught to chat.
Code: https://github.com/justanuragmaurya/ashLM

Also available: [ashLM-sft](https://huggingface.co/justanurag/ashLM-sft) (the instruct model) and
[ashLM](https://huggingface.co/justanurag/ashLM) (the final model, after RL on math).

## Training

| | |
|---|---|
| Data | 7.35B tokens of [ClimbMix](https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle), ~8 tokens per parameter |
| Steps | 7,007 steps of ~1M tokens (each 2,048-token row starts at the beginning of a document) |
| Compute | 181 minutes on 8×H200, ~51% of peak bf16 throughput |
| Optimizer | Muon (Polar Express, NorMuon, cautious weight decay) for matrices; AdamW for embeddings and scalars |
| Result | validation loss 0.699 bits per byte |

## Use it

```bash
git clone https://github.com/justanuragmaurya/ashLM && cd ashLM
uv sync
```

```python
from ashlm import hub
from ashlm.engine import Engine

model, tokenizer, config = hub.load("justanurag/ashLM-base", device="cuda")  # or "cpu"
prompt = tokenizer.encode("The capital of France is", bos=True)
completions, _ = Engine(model, tokenizer).generate_batch(prompt, max_tokens=40, temperature=0)
print(tokenizer.decode(completions[0]))
```

On a Linux GPU it uses FlashAttention-3; elsewhere (Mac, CPU) it falls back to PyTorch attention.

## Model

| | |
|---|---|
| Layers × width | 26 × 1664 (13 heads of 128) |
| Parameters | ~918M in weight matrices, 1.68B including embedding tables |
| Vocabulary / context | 32,768 tokens (own BPE tokenizer) / 2,048 tokens |
| Architecture | Pre-norm transformer: RoPE, QK-norm, ReLU² MLP, sliding-window attention (3 short layers of 512 tokens, then 1 full), value embeddings, residual lambdas, untied embeddings, logit soft-cap |
| Files | `model.safetensors` (exact training dtypes: fp32 matrices, bf16 embeddings), `config.json`, `tokenizer.tiktoken` |

## Limitations

- A small base model: it knows common facts but is often wrong, and cannot do arithmetic reliably.
- English only, 2,048-token context. Not instruction-tuned and no safety training: it continues
  whatever text it is given, including harmful text.

## License

Apache 2.0. Training data: ClimbMix (MIT).
The design follows Andrej Karpathy's [nanochat](https://github.com/karpathy/nanochat); the code was written from scratch.

# ashLM in the browser

Live at https://llm.anuragmaurya.com (deployed by Vercel from `main`, root directory `web`; also at ash-lm.vercel.app).

A chat app that runs ashLM entirely on the visitor's GPU with WebGPU. No server: the weights
(16-bit, 3.4 GB in 43 files) download from the `web/` folder of
[justanurag/ashLM](https://huggingface.co/justanurag/ashLM/tree/main/web) on Hugging Face, 8 files
at a time, checking each file's SHA-256, and are kept in the browser's Cache Storage so later
visits load in seconds; chats are saved in localStorage. `npm run dev` serves the model from `public/model`
instead; the production build uses the pinned Hugging Face URL in `src/state/engine.ts`.

```
src/lib/tokenizer.ts   the BPE tokenizer (same ids as Python's tiktoken)
src/lib/calculator.ts  the calculator tool (same results as ashlm/engine.py)
src/lib/chat.ts        the chat format (same tokens as ashlm/chat.py)
src/engine/kernels.ts  the forward pass as WebGPU compute shaders (WGSL)
src/engine/model.ts    loads the weights onto the GPU and runs the model, with a KV cache
src/engine/generate.ts writes replies token by token, running the calculator
src/engine/loader.ts   downloads the manifest, tokenizer and weight shards
tests/                 checks against answer keys made by `python -m scripts.web_fixtures`
```

```bash
npm install
npm test          # tokenizer, calculator and chat format vs. Python
npm run dev       # local dev server
```

To check the GPU engine against PyTorch, export the model and link it into `public/model`:

```bash
ASHLM_BASE_DIR=. uv run python -m scripts.export_web --out web_export/ashLM   # from the repo root
ln -s ../../web_export/ashLM web/public/model
```

then open http://localhost:5173/engine-test.html. It compares next-token scores and whole greedy
replies with `reference.json` (made by PyTorch from the same weights) and measures speed.

# ashLM in the browser

A chat app that runs ashLM entirely on the visitor's GPU with WebGPU. No server: the weights are
downloaded once from object storage and cached in the browser; chats are saved in localStorage.

```
src/lib/tokenizer.ts   the BPE tokenizer (same ids as Python's tiktoken)
src/lib/calculator.ts  the calculator tool (same results as ashlm/engine.py)
src/lib/chat.ts        the chat format (same tokens as ashlm/chat.py)
tests/                 checks against answer keys made by `python -m scripts.web_fixtures`
```

```bash
npm install
npm test          # tokenizer, calculator and chat format vs. Python
npm run dev       # local dev server
```

/**
 * The model, shared by the whole app: loading it once, and writing replies.
 *
 * React components read `status` with useEngine(); everything else goes through `engine`.
 * Replies arrive as parts that grow token by token: plain text, a calculator call, its result.
 */

import { useSyncExternalStore } from "react";
import { generate, type StopReason } from "../engine/generate";
import { clearModelCache, loadModel } from "../engine/loader";
import type { AshLM } from "../engine/model";
import { renderPrompt, type AssistantPart, type Message } from "../lib/chat";
import type { Tokenizer } from "../lib/tokenizer";

export type EngineStatus =
  | { kind: "idle" }
  | { kind: "unsupported"; reason: string }
  | { kind: "loading"; loaded: number; total: number; stage: "download" | "gpu"; fromCache?: number }
  | { kind: "ready"; totalBytes: number; stored: boolean; seconds: number }
  | { kind: "error"; message: string };

/**
 * Where the weights come from. The deployed site downloads the browser build from the web/ folder
 * of justanurag/ashLM on Hugging Face, pinned to the upload's commit so later changes to the repo
 * can never break it. `npm run dev` serves the local export from public/model instead.
 * VITE_MODEL_URL overrides both.
 */
const HF_MODEL_URL = "https://huggingface.co/justanurag/ashLM/resolve/d9bb6d56ac47a815d4f791a9f4764e56c5c7201d/web/";
export const MODEL_URL: string = import.meta.env.VITE_MODEL_URL ?? (import.meta.env.DEV ? "/model/" : HF_MODEL_URL);
export const MAX_CONTEXT = 2048;

export type ReplyOptions = { temperature: number; maxTokens: number; signal: AbortSignal };

class Engine {
  status: EngineStatus = "gpu" in navigator ? { kind: "idle" } : { kind: "unsupported", reason: "This browser has no WebGPU." };
  private listeners = new Set<() => void>();
  private model?: AshLM;
  private tok?: Tokenizer;
  private busy = false;

  subscribe = (fn: () => void) => {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  };

  private set(status: EngineStatus) {
    this.status = status;
    this.listeners.forEach((fn) => fn());
  }

  async load() {
    if (this.status.kind === "loading" || this.status.kind === "ready" || this.status.kind === "unsupported") return;
    this.set({ kind: "loading", loaded: 0, total: 0, stage: "download" });
    try {
      const start = performance.now();
      const { model, tokenizer, manifest, cached } = await loadModel(MODEL_URL, (p) => this.set({ kind: "loading", ...p }));
      this.model = model;
      this.tok = tokenizer;
      localStorage.setItem("ashlm.autoload", "1");
      this.set({ kind: "ready", totalBytes: manifest.total_bytes, stored: cached, seconds: (performance.now() - start) / 1000 });
    } catch (e) {
      const message = e instanceof Error ? e.message : String(e);
      this.set(/WebGPU|adapter|limits/.test(message) ? { kind: "unsupported", reason: message } : { kind: "error", message });
    }
  }

  /** Delete the stored weights from this device. The loaded model keeps working until the page closes. */
  async forget() {
    await clearModelCache();
    localStorage.removeItem("ashlm.autoload");
    if (this.status.kind === "ready") this.set({ ...this.status, stored: false });
  }

  /** The prompt for a conversation, dropping the oldest exchanges if it would overflow the context. */
  prompt(messages: Message[], room: number): number[] | null {
    let history = messages;
    for (;;) {
      const ids = renderPrompt(this.tok!, history);
      if (ids.length + room <= MAX_CONTEXT) return ids;
      if (history.length <= 1) return null; // the last message alone is too long
      history = history.slice(2); // drop the oldest question and its answer
    }
  }

  /**
   * Write a reply to `messages`. onParts is called with the reply so far after every token.
   * Returns why it stopped, or "too_long" if even the last message doesn't fit.
   */
  async reply(messages: Message[], opts: ReplyOptions, onParts: (parts: AssistantPart[]) => void):
    Promise<StopReason | "too_long"> {
    if (!this.model || !this.tok) throw new Error("model not loaded");
    if (this.busy) throw new Error("already writing a reply");
    this.busy = true;
    try {
      const tok = this.tok;
      const ids = this.prompt(messages, Math.min(opts.maxTokens, 256));
      if (!ids) return "too_long";
      const room = MAX_CONTEXT - ids.length;
      const sid = (n: string) => tok.specialId(`<|${n}|>`);
      const [pyStart, pyEnd, outStart, outEnd] = [sid("python_start"), sid("python_end"), sid("output_start"), sid("output_end")];
      const stop = new Set([sid("assistant_end"), sid("bos")]);

      // token ids per part; text is decoded from them so multi-byte characters come out whole
      const parts: { type: AssistantPart["type"]; ids: number[] }[] = [];
      const current = (type: AssistantPart["type"]) => {
        if (parts.length === 0 || parts[parts.length - 1].type !== type) parts.push({ type, ids: [] });
        return parts[parts.length - 1];
      };
      const emit = () => onParts(parts.map((p) => ({ type: p.type, text: tok.decode(p.ids).replace(/\uFFFD$/, "") })));

      const gen = generate(this.model, tok, ids, { temperature: opts.temperature, topK: 50,
        maxTokens: Math.min(opts.maxTokens, room), signal: opts.signal });
      let mode: AssistantPart["type"] = "text";
      for (;;) {
        const { value, done } = await gen.next();
        if (done) {
          emit();
          return value;
        }
        const t = value.token;
        if (stop.has(t)) continue;
        if (t === pyStart) { mode = "python"; parts.push({ type: "python", ids: [] }); continue; }
        if (t === pyEnd) { mode = "text"; continue; }
        if (t === outStart) { mode = "python_output"; parts.push({ type: "python_output", ids: [] }); continue; }
        if (t === outEnd) { mode = "text"; continue; }
        current(mode).ids.push(t);
        emit();
      }
    } finally {
      this.busy = false;
    }
  }
}

export const engine = new Engine();

export function useEngine(): EngineStatus {
  return useSyncExternalStore(engine.subscribe, () => engine.status);
}

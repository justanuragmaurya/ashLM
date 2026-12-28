/**
 * Writing a reply token by token, with the calculator, as ashlm/engine.py does for one sample.
 *
 * Each step: get the next-token scores, pick a token (greedy or sampled), hand it to the caller,
 * feed it back in. When the model closes a calculator call (<|python_start|> 17*23 <|python_end|>),
 * our code computes the result and inserts <|output_start|> 391 <|output_end|> itself ("forced"
 * tokens: the model didn't choose them). An invalid call gets no output; the model just carries on.
 * The reply ends at <|assistant_end|> (or <|bos|>), at maxTokens, or when the context is full.
 *
 * Two speed-ups that don't change the result:
 * - the calculator's output tokens are fed to the GPU in one pass instead of one by one;
 * - the prompt reuses whatever the KV cache already holds (the earlier part of the conversation),
 *   so a follow-up message only processes the new tokens.
 */

import { calculator } from "../lib/calculator";
import type { Tokenizer } from "../lib/tokenizer";
import type { AshLM } from "./model";

export type GenerateOptions = {
  maxTokens?: number;
  temperature?: number; // 0 = always the likeliest token
  topK?: number;
  signal?: AbortSignal;
  random?: () => number;
};
export type GenerateEvent = { token: number; forced: boolean };
export type StopReason = "end" | "max_tokens" | "context_full" | "aborted";

export function sample(logits: Float32Array, temperature: number, topK: number, random: () => number): number {
  if (temperature === 0) {
    let best = 0;
    for (let i = 1; i < logits.length; i++) if (logits[i] > logits[best]) best = i;
    return best;
  }
  const ids = Array.from(logits.keys()).sort((a, b) => logits[b] - logits[a]).slice(0, Math.max(1, topK));
  const top = logits[ids[0]];
  const weights = ids.map((i) => Math.exp((logits[i] - top) / temperature));
  let r = random() * weights.reduce((a, w) => a + w, 0);
  for (let k = 0; k < ids.length; k++) {
    r -= weights[k];
    if (r <= 0) return ids[k];
  }
  return ids[ids.length - 1];
}

export async function* generate(model: AshLM, tok: Tokenizer, prompt: number[], opts: GenerateOptions = {}):
  AsyncGenerator<GenerateEvent, StopReason> {
  const { maxTokens = 512, temperature = 0.7, topK = 50, signal, random = Math.random } = opts;
  const sid = (name: string) => tok.specialId(`<|${name}|>`);
  const stop = new Set([sid("assistant_end"), sid("bos")]);
  const [pyStart, pyEnd, outStart, outEnd] = [sid("python_start"), sid("python_end"), sid("output_start"), sid("output_end")];

  // reuse the cached prefix; at least one prompt token must be fed to get fresh scores
  let same = 0;
  const cached = model.cached;
  while (same < cached.length && same < prompt.length && cached[same] === prompt[same]) same++;
  same = Math.min(same, prompt.length - 1);
  model.rewind(same);
  if (model.pos + (prompt.length - same) > model.maxLen) return "context_full";
  let logits = await model.forward(prompt.slice(same));

  let inPython = false;
  let expr: number[] = [];
  for (let step = 0; step < maxTokens; ) {
    if (signal?.aborted) return "aborted";
    const token = sample(logits, temperature, topK, random);
    yield { token, forced: false };
    step++;
    if (stop.has(token)) return "end";

    const feed = [token];
    if (token === pyStart) {
      inPython = true;
      expr = [];
    } else if (token === pyEnd && inPython) {
      inPython = false;
      const result = calculator(tok.decode(expr));
      if (result !== null) {
        for (const forced of [outStart, ...tok.encode(result), outEnd]) {
          if (step >= maxTokens) return "max_tokens";
          yield { token: forced, forced: true };
          feed.push(forced);
          step++;
        }
      }
    } else if (inPython) {
      expr.push(token);
    }
    if (step >= maxTokens) return "max_tokens";
    if (model.pos + feed.length > model.maxLen) return "context_full";
    logits = await model.forward(feed);
  }
  return "max_tokens";
}

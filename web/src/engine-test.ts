/**
 * Checks the WebGPU engine against reference.json (what PyTorch computed for the same weights),
 * then measures speed. Open /engine-test.html with the exported model served at /model/.
 */
import { generate } from "./engine/generate";
import { loadModel } from "./engine/loader";

type Ref = {
  forward: { kind: string; ids: number[]; last_logits_f32_b64: string; first_logits_f32_b64: string; top10: [number, number][] }[];
  generate: { prompt: string; prompt_ids: number[]; tokens: number[]; forced?: number[]; text: string }[];
};

const out = document.getElementById("out")!;
const lines: string[] = [];
const log = (s: string) => { lines.push(s); out.textContent = lines.join("\n"); };
const f32 = (b64: string) => new Float32Array(Uint8Array.from(atob(b64), (c) => c.charCodeAt(0)).buffer);
const argmax = (a: Float32Array) => a.reduce((best, v, i) => (v > a[best] ? i : best), 0);
const topIds = (a: Float32Array, k: number) => Array.from(a.keys()).sort((x, y) => a[y] - a[x]).slice(0, k);

function compare(name: string, got: Float32Array, want: Float32Array) {
  let maxDiff = 0;
  for (let i = 0; i < want.length; i++) maxDiff = Math.max(maxDiff, Math.abs(got[i] - want[i]));
  const sameTop = JSON.stringify(topIds(got, 10)) === JSON.stringify(topIds(want, 10));
  const ok = argmax(got) === argmax(want) && maxDiff < 0.05;
  log(`${ok ? "PASS" : "FAIL"} ${name}: max |Δlogit| ${maxDiff.toExponential(2)}, argmax ${argmax(got)} vs ${argmax(want)}, top-10 order ${sameTop ? "same" : "differs"}`);
  return { name, ok, maxDiff, sameTop };
}

async function main() {
  const t0 = performance.now();
  const { model, tokenizer } = await loadModel("/model/", (p) => {
    out.textContent = `${lines.join("\n")}\n${p.stage} ${(p.loaded / 1e9).toFixed(2)} / ${(p.total / 1e9).toFixed(2)} GB`;
  });
  log(`loaded in ${((performance.now() - t0) / 1000).toFixed(1)} s`);
  const ref: Ref = await (await fetch("/model/reference.json")).json();
  const results: unknown[] = [];

  for (const [i, f] of ref.forward.entries()) {
    model.rewind(0);
    results.push(compare(`forward ${i} (${f.kind}, ${f.ids.length} tokens), last position`, await model.forward(f.ids), f32(f.last_logits_f32_b64)));
    model.rewind(0);
    results.push(compare(`forward ${i}, first position`, await model.forward(f.ids.slice(0, 1)), f32(f.first_logits_f32_b64)));
  }
  // token by token through the cache must give the same scores as one pass
  model.rewind(0);
  const ids = ref.forward[1].ids;
  let last: Float32Array = new Float32Array();
  for (const id of ids) last = await model.forward([id]);
  results.push(compare("forward 1 fed one token at a time (KV cache)", last, f32(ref.forward[1].last_logits_f32_b64)));

  for (const g of ref.generate) {
    model.rewind(0);
    const tokens: number[] = [];
    const forced: number[] = [];
    const gen = generate(model, tokenizer, g.prompt_ids, { temperature: 0, maxTokens: g.tokens.length });
    for await (const e of gen) { tokens.push(e.token); forced.push(e.forced ? 1 : 0); }
    const ok = JSON.stringify(tokens) === JSON.stringify(g.tokens) && (!g.forced || JSON.stringify(forced) === JSON.stringify(g.forced));
    log(`${ok ? "PASS" : "FAIL"} generate ${JSON.stringify(g.prompt)} -> ${JSON.stringify(tokenizer.decode(tokens))}`);
    if (!ok) log(`     want ${JSON.stringify(g.text)}`);
    results.push({ name: `generate ${g.prompt}`, ok });
  }

  // speed: a long prompt, then generation
  const text = "The history of science is the study of how people came to understand the natural world. ".repeat(40);
  const prompt = tokenizer.encode(text).slice(0, 1000);
  model.rewind(0);
  let t = performance.now();
  await model.forward(prompt);
  const prefill = prompt.length / ((performance.now() - t) / 1000);
  let n = 0;
  t = performance.now();
  for await (const _ of generate(model, tokenizer, [...prompt], { temperature: 0, maxTokens: 100 })) n++;
  const decode = n / ((performance.now() - t) / 1000);
  log(`speed: prompt ${prefill.toFixed(0)} tokens/s (${prompt.length} tokens), generation ${decode.toFixed(1)} tokens/s (${n} tokens)`);

  const passed = (results as { ok: boolean }[]).every((r) => r.ok);
  log(passed ? "\nALL PASS" : "\nSOME FAILED");
  (window as unknown as { __result: unknown }).__result = { passed, results, prefill, decode };
}

main().catch((e) => { log(`ERROR: ${e?.stack ?? e}`); (window as unknown as { __result: unknown }).__result = { error: String(e) }; });

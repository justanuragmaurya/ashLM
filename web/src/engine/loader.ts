/**
 * Getting the model into the page: the manifest, the tokenizer and the weight shards, downloaded
 * a few at a time with progress, then a WebGPU device with limits big enough for the largest tensor.
 */

import { Tokenizer } from "../lib/tokenizer";
import { AshLM, type Manifest } from "./model";

export type Progress = { loaded: number; total: number; stage: "download" | "gpu" };

async function fetchBytes(url: string, onBytes: (n: number) => void): Promise<ArrayBuffer> {
  const res = await fetch(url);
  if (!res.ok || !res.body) throw new Error(`${url}: HTTP ${res.status}`);
  const size = Number(res.headers.get("content-length")) || 0;
  const out = new Uint8Array(size);
  const parts: Uint8Array[] = [];
  let got = 0;
  const reader = res.body.getReader();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (size && got + value.length <= size) out.set(value, got);
    else parts.push(value);
    got += value.length;
    onBytes(value.length);
  }
  if (size && got === size && parts.length === 0) return out.buffer;
  const all = new Uint8Array(got); // no or wrong content-length: stitch the pieces together
  let o = 0;
  for (const p of [out.subarray(0, Math.min(size, got)), ...parts]) { all.set(p, o); o += p.length; }
  return all.buffer;
}

export async function gpuDevice(): Promise<GPUDevice> {
  if (!("gpu" in navigator)) throw new Error("This browser has no WebGPU.");
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) throw new Error("No WebGPU adapter (GPU) is available.");
  const want = 160 * 2 ** 20; // the output head and embedding tensors are ~104 MiB
  if (adapter.limits.maxStorageBufferBindingSize < want || adapter.limits.maxBufferSize < want) {
    throw new Error("This GPU's buffer limits are too small for ashLM.");
  }
  return adapter.requestDevice({
    requiredLimits: {
      maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
      maxBufferSize: adapter.limits.maxBufferSize,
    },
  });
}

// Files downloaded at once. Measured on a ~80 Mbit/s line from Hugging Face: 1 at a time ~7 MB/s,
// 4 ~8 MB/s, 8 ~10 MB/s, 12 no better. Parallel streams also keep a slow one from stalling the bar.
export const DOWNLOAD_CONCURRENCY = 8;

export async function loadModel(baseUrl: string, onProgress: (p: Progress) => void = () => {},
  concurrency = DOWNLOAD_CONCURRENCY):
  Promise<{ model: AshLM; tokenizer: Tokenizer; manifest: Manifest; device: GPUDevice }> {
  const base = baseUrl.endsWith("/") ? baseUrl : baseUrl + "/";
  const manifest: Manifest = await (await fetch(base + "manifest.json")).json();
  if (manifest.format !== "ashlm-web-1") throw new Error(`unknown model format ${manifest.format}`);
  const tokenizer = new Tokenizer(await (await fetch(base + manifest.tokenizer.file)).text(),
    manifest.tokenizer.special_tokens);
  const device = await gpuDevice();

  const shards: ArrayBuffer[] = new Array(manifest.shards.length);
  let loaded = 0;
  const total = manifest.total_bytes;
  let next = 0;
  const worker = async () => {
    while (next < manifest.shards.length) {
      const i = next++;
      shards[i] = await fetchBytes(base + manifest.shards[i].file, (n) => {
        loaded += n;
        onProgress({ loaded, total, stage: "download" });
      });
    }
  };
  await Promise.all(Array.from({ length: concurrency }, worker));
  onProgress({ loaded: total, total, stage: "gpu" });
  const model = await AshLM.create(device, manifest, (i) => shards[i]);
  return { model, tokenizer, manifest, device };
}

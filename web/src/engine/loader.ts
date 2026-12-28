/**
 * Getting the model into the page: the manifest, the tokenizer and the weight shards, downloaded
 * a few at a time with progress, then a WebGPU device with limits big enough for the largest tensor.
 */

import { Tokenizer } from "../lib/tokenizer";
import { AshLM, type Manifest } from "./model";

export type Progress = { loaded: number; total: number; stage: "download" | "gpu"; fromCache?: number };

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

/**
 * Downloaded weights are kept in the browser's Cache Storage, keyed by each file's SHA-256, so a
 * later visit loads them from disk in seconds instead of downloading 3.4 GB again. Cache Storage
 * (rather than the file-system API) works the same in Chrome, Edge, Safari and Firefox, and stores
 * large files fine. A file is only stored after its SHA-256 matches the manifest, so a broken or
 * partial download is never kept. Files from older model versions are deleted after a load.
 */
const CACHE_NAME = "ashlm-weights-v1";
const cacheKey = (sha256: string) => `${location.origin}/__ashlm_weights__/${sha256}.bin`;

async function openCache(): Promise<Cache | null> {
  try {
    return "caches" in globalThis ? await caches.open(CACHE_NAME) : null;
  } catch {
    return null; // e.g. some private-browsing modes: just download every time
  }
}

async function sha256Hex(data: ArrayBuffer): Promise<string> {
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", data));
  return Array.from(digest, (b) => b.toString(16).padStart(2, "0")).join("");
}

/** Download one shard, check it against the manifest, retrying network or checksum failures. */
async function downloadShard(url: string, sha256: string, onBytes: (n: number) => void): Promise<ArrayBuffer> {
  for (let attempt = 1; ; attempt++) {
    let got = 0;
    try {
      const data = await fetchBytes(url, (n) => { got += n; onBytes(n); });
      if ((await sha256Hex(data)) !== sha256) throw new Error(`${url}: checksum mismatch`);
      return data;
    } catch (e) {
      onBytes(-got); // take this attempt's bytes back off the progress bar
      if (attempt >= 3) throw e;
      await new Promise((r) => setTimeout(r, 1000 * attempt));
    }
  }
}

/** Small files: from the network, falling back to the cached copy when offline. */
async function fetchSmall(cache: Cache | null, url: string): Promise<Response> {
  try {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
    await cache?.put(url, res.clone()).catch(() => {});
    return res;
  } catch (e) {
    const cached = await cache?.match(url);
    if (cached) return cached;
    throw e;
  }
}

/** Whether every shard of this manifest is already stored on this device. */
export async function isCached(manifest: Manifest): Promise<boolean> {
  const cache = await openCache();
  if (!cache) return false;
  for (const s of manifest.shards) if (!(await cache.match(cacheKey(s.sha256)))) return false;
  return true;
}

/** Remove the stored model from this device (it downloads again next time). */
export async function clearModelCache(): Promise<void> {
  if ("caches" in globalThis) await caches.delete(CACHE_NAME);
}

export type LoadResult = { model: AshLM; tokenizer: Tokenizer; manifest: Manifest; device: GPUDevice;
  fromCache: number; downloaded: number; cached: boolean };

export async function loadModel(baseUrl: string, onProgress: (p: Progress) => void = () => {},
  concurrency = DOWNLOAD_CONCURRENCY): Promise<LoadResult> {
  const base = baseUrl.endsWith("/") ? baseUrl : baseUrl + "/";
  const cache = await openCache();
  const manifest: Manifest = await (await fetchSmall(cache, base + "manifest.json")).json();
  if (manifest.format !== "ashlm-web-1") throw new Error(`unknown model format ${manifest.format}`);
  const tokenizer = new Tokenizer(await (await fetchSmall(cache, base + manifest.tokenizer.file)).text(),
    manifest.tokenizer.special_tokens);
  const device = await gpuDevice();

  // Store downloads only if there's room; ask the browser not to evict them under storage pressure.
  let store = cache !== null;
  if (store && navigator.storage?.estimate) {
    const { quota = 0, usage = 0 } = await navigator.storage.estimate();
    store = quota - usage > manifest.total_bytes * 1.1;
  }
  if (store) void navigator.storage?.persist?.().catch(() => false);

  const shards: ArrayBuffer[] = new Array(manifest.shards.length);
  const total = manifest.total_bytes;
  let loaded = 0;
  let fromCache = 0;
  let downloaded = 0;
  let next = 0;
  const report = () => onProgress({ loaded, total, stage: "download", fromCache });
  const worker = async () => {
    while (next < manifest.shards.length) {
      const i = next++;
      const info = manifest.shards[i];
      const hit = await cache?.match(cacheKey(info.sha256));
      if (hit) {
        const data = await hit.arrayBuffer();
        if (data.byteLength === info.bytes) {
          shards[i] = data;
          loaded += info.bytes;
          fromCache += info.bytes;
          report();
          continue;
        }
      }
      const data = await downloadShard(base + info.file, info.sha256, (n) => { loaded += n; report(); });
      downloaded += info.bytes;
      shards[i] = data;
      if (store && cache) {
        // a copy goes to storage; if the disk fills up, stop storing but keep loading
        await cache.put(cacheKey(info.sha256), new Response(data)).catch(() => { store = false; });
      }
    }
  };
  await Promise.all(Array.from({ length: concurrency }, worker));

  if (cache) { // forget files that no longer belong to the current model
    const keep = new Set(manifest.shards.map((s) => cacheKey(s.sha256)));
    for (const req of await cache.keys()) {
      if (req.url.includes("/__ashlm_weights__/") && !keep.has(req.url)) await cache.delete(req);
    }
  }
  onProgress({ loaded: total, total, stage: "gpu", fromCache });
  const model = await AshLM.create(device, manifest, (i) => shards[i]);
  return { model, tokenizer, manifest, device, fromCache, downloaded, cached: store || fromCache === total };
}

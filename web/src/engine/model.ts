/**
 * ashLM on WebGPU: loads the exported weights and runs the forward pass from ashlm/model.py.
 *
 * Where things live:
 * - GPU: every weight matrix (bf16), the output head, the KV cache (float32, 2,048 positions) and
 *   the activations for up to CHUNK tokens at a time.
 * - CPU (plain JS memory): the input embedding and the 13 value-embedding tables. They are lookup
 *   tables: each token needs one row from each, so the rows are copied to the GPU per call instead
 *   of keeping 1.5 GB of tables on the GPU. The first embedding steps (RMSNorm, smear) run here too.
 *
 * The KV cache holds the keys and values of every token seen so far, so a new token costs one
 * position of work. `forward(ids)` continues from where the last call stopped; `rewind(n)` goes back
 * to n tokens, e.g. to reuse a conversation's earlier tokens when the user sends the next message.
 */

import { ATTENTION, GEMM, MATVEC, MIX, RMSNORM, ROPE, VALUE_EMBED } from "./kernels";

export type Manifest = {
  format: string;
  config: { n_layer: number; n_embd: number; n_head: number; n_kv_head: number; vocab_size: number;
    sequence_len: number; window_pattern: string; short_window: number };
  constants: { softcap: number; rope_base: number; smear_channels: number; ve_gate_channels: number };
  tokenizer: { file: string; special_tokens: Record<string, number> };
  tensors: Record<string, { shape: number[]; dtype: "bf16" | "f32"; shard: number; offset: number; bytes: number }>;
  shards: { file: string; bytes: number; sha256: string }[];
  total_bytes: number;
};

export const CHUNK = 128; // tokens per GPU pass when reading a long prompt
const SLOT = 256; // bytes per uniform block (WebGPU's offset alignment)
const EPS = 1.1920928955078125e-7;

/** One GPU dispatch. `only`: 1 = run only for single-token calls, 2 = only for multi-token ones. */
type Step = { pipeline: GPUComputePipeline; bind: GPUBindGroup; slot: number; params: (T: number, pos: number) => number[];
  groups: (T: number) => [number, number?, number?]; floatParams?: boolean[]; only?: 1 | 2 };

/** Bytes for a tensor from the downloaded shards. */
export type ShardSource = (shard: number) => ArrayBuffer;

export class AshLM {
  readonly C: number;
  readonly L: number;
  readonly H: number;
  readonly maxLen: number;
  pos = 0;
  private device: GPUDevice;
  private m: Manifest;
  private wte: Uint16Array;
  private valueEmbeds = new Map<number, Uint16Array>();
  private scalars: { resid: Float32Array; x0: Float32Array; smear: number; backout: number; smearGate: Float32Array };
  private prev: Float32Array | null = null; // smear: the previous token's (normalized) embedding
  private tokens: number[] = []; // what the cache holds, for rewind()
  private buf: Record<string, GPUBuffer> = {};
  private veBufs = new Map<number, GPUBuffer>();
  private uniforms: GPUBuffer;
  private slots = 0;
  private layerSteps: Step[][] = [];
  private finalSteps: Step[] = [];
  private pipes: Record<string, GPUComputePipeline> = {};

  private constructor(device: GPUDevice, m: Manifest, shards: ShardSource) {
    this.device = device;
    this.m = m;
    const c = m.config;
    this.C = c.n_embd;
    this.L = c.n_layer;
    this.H = c.n_head;
    this.maxLen = c.sequence_len;
    const u16 = (name: string) => { const v = this.tensor(shards, name); return new Uint16Array(v.buffer, v.byteOffset, v.byteLength / 2); };
    const f32 = (name: string) => { const v = this.tensor(shards, name); return new Float32Array(v.buffer, v.byteOffset, v.byteLength / 4); };
    this.wte = u16("wte.weight");
    for (let i = 0; i < this.L; i++) {
      if (m.tensors[`value_embeds.${i}.weight`]) this.valueEmbeds.set(i, u16(`value_embeds.${i}.weight`));
    }
    this.scalars = {
      resid: f32("resid_lambdas"), x0: f32("x0_lambdas"), smear: f32("smear_lambda")[0],
      backout: f32("backout_lambda")[0], smearGate: f32("smear_gate.weight"),
    };
    this.uniforms = device.createBuffer({ size: SLOT * 512, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  }

  /** A tensor's bytes: a view into its downloaded shard, not a copy. */
  private tensor(shards: ShardSource, name: string): Uint8Array {
    const info = this.m.tensors[name];
    if (!info) throw new Error(`missing tensor ${name}`);
    return new Uint8Array(shards(info.shard), info.offset, info.bytes);
  }

  static async create(device: GPUDevice, manifest: Manifest, shards: ShardSource): Promise<AshLM> {
    const model = new AshLM(device, manifest, shards);
    await model.init(shards);
    return model;
  }

  private storage(name: string, bytes: number, extra = 0): GPUBuffer {
    const b = this.device.createBuffer({ label: name, size: Math.max(16, bytes),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC | extra });
    this.buf[name] = b;
    return b;
  }

  /** Upload bf16 matrices (several tensors can be concatenated into one buffer, e.g. q|k|v). */
  private weights(name: string, shards: ShardSource, tensors: string[]): GPUBuffer {
    const sizes = tensors.map((n) => this.m.tensors[n].bytes);
    const b = this.storage(name, sizes.reduce((a, s) => a + s, 0));
    let offset = 0;
    tensors.forEach((n, i) => {
      this.device.queue.writeBuffer(b, offset, this.tensor(shards, n));
      offset += sizes[i];
    });
    return b;
  }

  private pipeline(name: string, code: string): GPUComputePipeline {
    this.pipes[name] ??= this.device.createComputePipeline({
      label: name, layout: "auto", compute: { module: this.device.createShaderModule({ label: name, code }), entryPoint: "main" },
    });
    return this.pipes[name];
  }

  private step(pipe: GPUComputePipeline, buffers: GPUBuffer[], params: Step["params"], groups: Step["groups"],
    floatParams?: boolean[]): Step {
    const slot = this.slots++;
    const entries: GPUBindGroupEntry[] = [{ binding: 0, resource: { buffer: this.uniforms, offset: slot * SLOT, size: 16 } }];
    buffers.forEach((buffer, i) => entries.push({ binding: i + 1, resource: { buffer } }));
    return { pipeline: pipe, bind: this.device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries }), slot,
      params, groups, floatParams };
  }

  private async init(shards: ShardSource) {
    const { C, L, H } = this;
    const c = this.m.config;
    const f32 = 4;
    // activations, sized for one chunk
    const X = this.storage("x", CHUNK * C * f32);
    const X0 = this.storage("x0", CHUNK * C * f32);
    const XN = this.storage("xn", CHUNK * C * f32);
    const XM = this.storage("xmid", CHUNK * C * f32);
    const QKV = this.storage("qkv", CHUNK * 3 * C * f32);
    const Y = this.storage("y", CHUNK * C * f32);
    const HID = this.storage("hidden", CHUNK * 4 * C * f32);
    const XF = this.storage("xfinal", C * f32);
    const LOGITS = this.storage("logits", c.vocab_size * f32);
    this.buf.read = this.device.createBuffer({ size: c.vocab_size * f32, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });

    // rotary tables: cos/sin of position * frequency, computed like PyTorch in float32
    const half = C / H / 2;
    const cos = new Float32Array(this.maxLen * half);
    const sin = new Float32Array(this.maxLen * half);
    for (let c2 = 0; c2 < half; c2++) {
      const invFreq = Math.fround(Math.pow(this.m.constants.rope_base, -Math.fround((2 * c2) / (2 * half))));
      for (let pos = 0; pos < this.maxLen; pos++) {
        const angle = Math.fround(pos * invFreq);
        cos[pos * half + c2] = Math.cos(angle);
        sin[pos * half + c2] = Math.sin(angle);
      }
    }
    const COS = this.storage("cos", cos.byteLength);
    const SIN = this.storage("sin", sin.byteLength);
    this.device.queue.writeBuffer(COS, 0, cos);
    this.device.queue.writeBuffer(SIN, 0, sin);

    const matvec = this.pipeline("matvec", MATVEC);
    const gemm = this.pipeline("gemm", GEMM);
    const norm = this.pipeline("rmsnorm", RMSNORM);
    const mix = this.pipeline("mix", MIX);
    const ve = this.pipeline("value_embed", VALUE_EMBED);
    const rope = this.pipeline("rope", ROPE);
    const attn = this.pipeline("attention", ATTENTION);

    // a matmul step: x (T × K) times W (N × K)ᵀ into y; picks the one-token or many-token kernel
    const mm = (x: GPUBuffer, w: GPUBuffer, y: GPUBuffer, N: number, K: number, mode: number): Step[] => {
      const params = (T: number) => [T, N, K, mode];
      return [
        { ...this.step(matvec, [x, w, y], params, () => (N > 65535 ? [65535, Math.ceil(N / 65535)] : [N])), only: 1 },
        { ...this.step(gemm, [x, w, y], params, (T) => [Math.ceil(N / 64), Math.ceil(T / 64)]), only: 2 },
      ];
    };
    const flat = (n: (T: number) => number) => (T: number): [number, number?] => {
      const groups = Math.ceil(n(T) / 256);
      return groups > 65535 ? [65535, Math.ceil(groups / 65535)] : [groups];
    };

    for (let i = 0; i < L; i++) {
      const pre = `blocks.${i}`;
      const Wqkv = this.weights(`${pre}.qkv`, shards, [`${pre}.attn.c_q.weight`, `${pre}.attn.c_k.weight`, `${pre}.attn.c_v.weight`]);
      const Wo = this.weights(`${pre}.o`, shards, [`${pre}.attn.c_proj.weight`]);
      const Wfc = this.weights(`${pre}.fc`, shards, [`${pre}.mlp.c_fc.weight`]);
      const Wp = this.weights(`${pre}.proj`, shards, [`${pre}.mlp.c_proj.weight`]);
      const K = this.storage(`${pre}.kcache`, this.maxLen * C * f32);
      const V = this.storage(`${pre}.vcache`, this.maxLen * C * f32);
      const letter = c.window_pattern[i % c.window_pattern.length];
      const window = i === L - 1 || letter === "L" ? -1 : c.short_window;
      const resid = this.scalars.resid[i], x0 = this.scalars.x0[i];

      const steps: Step[] = [
        this.step(mix, [X, X0], (T) => [T * C, resid, x0, 0], flat((T) => T * C), [false, true, true, false]),
        this.step(norm, [X, X, XN], () => [C, 0, 0, 0], (T) => [T], [false, false, false, true]),
        ...mm(XN, Wqkv, QKV, 3 * C, C, 0),
      ];
      if (this.valueEmbeds.has(i)) {
        const gate = this.storage(`${pre}.vegate`, this.m.tensors[`${pre}.attn.ve_gate.weight`].bytes);
        this.device.queue.writeBuffer(gate, 0, this.tensor(shards, `${pre}.attn.ve_gate.weight`));
        const veBuf = this.storage(`${pre}.ve`, (CHUNK * C) / 2 * 4);
        this.veBufs.set(i, veBuf);
        steps.push(this.step(ve, [XN, gate, veBuf, QKV], (T) => [T, C, C / H, this.m.constants.ve_gate_channels],
          flat((T) => T * C)));
      }
      steps.push(
        this.step(rope, [QKV, COS, SIN, K, V], (T, pos) => [T, pos, C, H], (T) => [Math.ceil((T * H * 3) / 64)]),
        this.step(attn, [QKV, K, V, Y], (T, pos) => [T, pos, C, window], (T) => [T, H]),
        ...mm(Y, Wo, X, C, C, 1),
        this.step(norm, [X, X, XN], () => [C, 0, 0, 0], (T) => [T], [false, false, false, true]),
        ...mm(XN, Wfc, HID, 4 * C, C, 2),
        ...mm(HID, Wp, X, C, 4 * C, 1),
      );
      this.layerSteps.push(steps);
    }

    const Wlm = this.weights("lm_head", shards, ["lm_head.weight"]);
    const backout = this.scalars.backout;
    // Only the last token's next-token scores are needed: normalize that one row, then the output
    // head with the one-token kernel, whatever the chunk size.
    this.finalSteps = [
      this.step(norm, [X, XM, XF], (T) => [C, T - 1, 1, backout], () => [1], [false, false, false, true]),
      this.step(matvec, [XF, Wlm, LOGITS], () => [1, c.vocab_size, C, 3], () => [c.vocab_size]),
    ];
    await this.device.queue.onSubmittedWorkDone();
  }

  /** Embedding rows on the CPU: look up, RMS-normalize, then smear in the previous token. */
  private embed(ids: number[]): Float32Array {
    const { C } = this;
    const S = this.m.constants.smear_channels;
    const raw = new Float32Array(ids.length * C);
    const u32 = new Uint32Array(raw.buffer);
    ids.forEach((id, t) => {
      const row = this.wte.subarray(id * C, (id + 1) * C);
      for (let i = 0; i < C; i++) u32[t * C + i] = row[i] << 16; // bf16 -> float32
      let ss = 0;
      for (let i = 0; i < C; i++) ss += raw[t * C + i] * raw[t * C + i];
      const scale = 1 / Math.sqrt(Math.fround(ss / C) + EPS);
      for (let i = 0; i < C; i++) raw[t * C + i] = Math.fround(raw[t * C + i] * scale);
    });
    const out = new Float32Array(raw);
    ids.forEach((_, t) => {
      const prev = t === 0 ? this.prev : raw.subarray((t - 1) * C, t * C);
      if (!prev) return; // the very first token has no previous token
      let z = 0;
      for (let i = 0; i < S; i++) z += this.scalars.smearGate[i] * raw[t * C + i];
      const gate = this.scalars.smear / (1 + Math.exp(-z));
      for (let i = 0; i < C; i++) out[t * C + i] = Math.fround(raw[t * C + i] + gate * prev[i]);
    });
    this.prev = raw.slice((ids.length - 1) * C);
    return out;
  }

  /** Forget the cache back to the first n tokens (0 = start over). */
  rewind(n: number) {
    n = Math.min(n, this.tokens.length);
    this.tokens.length = n;
    this.pos = n;
    if (n === 0) {
      this.prev = null;
    } else {
      this.embed([this.tokens[n - 1]]); // smear needs the last kept token's (pre-smear) embedding
    }
  }

  get cached(): readonly number[] {
    return this.tokens;
  }

  /** Feed tokens after the cached ones; returns the logits for the token that comes next. */
  async forward(ids: number[]): Promise<Float32Array> {
    if (ids.length === 0) throw new Error("nothing to feed");
    if (this.pos + ids.length > this.maxLen) throw new Error(`context full (${this.maxLen} tokens)`);
    for (let start = 0; start < ids.length; start += CHUNK) {
      const chunk = ids.slice(start, start + CHUNK);
      this.run(chunk, start + CHUNK >= ids.length);
      this.pos += chunk.length;
      this.tokens.push(...chunk);
    }
    const read = this.buf.read;
    await read.mapAsync(GPUMapMode.READ);
    const logits = new Float32Array(read.getMappedRange().slice(0));
    read.unmap();
    return logits;
  }

  private run(ids: number[], last: boolean) {
    const T = ids.length;
    const { C, device } = this;
    const q = device.queue;
    q.writeBuffer(this.buf.x0, 0, this.embed(ids));
    for (const [layer, veBuf] of this.veBufs) {
      const table = this.valueEmbeds.get(layer)!;
      const rows = new Uint16Array(T * C);
      ids.forEach((id, t) => rows.set(table.subarray(id * C, (id + 1) * C), t * C));
      q.writeBuffer(veBuf, 0, rows);
    }

    const all = [...this.layerSteps.flat(), ...(last ? this.finalSteps : [])];
    const data = new ArrayBuffer(this.slots * SLOT);
    for (const s of all) {
      if (s.only === (T === 1 ? 2 : 1)) continue;
      const values = s.params(T, this.pos);
      const u = new Uint32Array(data, s.slot * SLOT, 4);
      const f = new Float32Array(data, s.slot * SLOT, 4);
      const i32 = new Int32Array(data, s.slot * SLOT, 4);
      values.forEach((v, k) => {
        if (s.floatParams?.[k]) f[k] = v;
        else if (v < 0) i32[k] = v;
        else u[k] = v;
      });
    }
    q.writeBuffer(this.uniforms, 0, data);

    const enc = device.createCommandEncoder();
    enc.copyBufferToBuffer(this.buf.x0, 0, this.buf.x, 0, T * C * 4);
    const middle = Math.floor(this.L / 2);
    const runSteps = (steps: Step[]) => {
      const pass = enc.beginComputePass();
      for (const s of steps) {
        if (s.only === (T === 1 ? 2 : 1)) continue;
        pass.setPipeline(s.pipeline);
        pass.setBindGroup(0, s.bind);
        const [gx, gy = 1, gz = 1] = s.groups(T);
        pass.dispatchWorkgroups(gx, gy, gz);
      }
      pass.end();
    };
    this.layerSteps.forEach((steps, i) => {
      runSteps(steps);
      if (i === middle) enc.copyBufferToBuffer(this.buf.x, 0, this.buf.xmid, 0, T * C * 4);
    });
    if (last) {
      runSteps(this.finalSteps);
      enc.copyBufferToBuffer(this.buf.logits, 0, this.buf.read, 0, this.buf.read.size);
    }
    q.submit([enc.finish()]);
  }
}

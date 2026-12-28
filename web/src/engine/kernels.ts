/**
 * ashLM's forward pass as WebGPU compute shaders (WGSL), one small program per operation.
 *
 * Conventions shared by every kernel:
 * - Activations are float32, one row per token: x[t * width + i].
 * - Weight matrices are bfloat16 stored two per u32, in PyTorch's (out, in) row-major layout.
 *   Element 2j sits in the low 16 bits, 2j+1 in the high 16 bits. A bf16 is the top half of a
 *   float32, so unpacking is a shift or a mask, then a bitcast.
 * - Each dispatch reads a small uniform block `p` with its sizes and options.
 */

const BF16 = /* wgsl */ `
fn bf16lo(w: u32) -> f32 { return bitcast<f32>(w << 16u); }
fn bf16hi(w: u32) -> f32 { return bitcast<f32>(w & 0xffff0000u); }
`;

/** What a matmul does with each result: store it, add it, ReLU² it (MLP), or soft-cap it (logits). */
const EPILOGUE = /* wgsl */ `
fn softcap(v: f32) -> f32 {
  // 15 * tanh(v / 15), with tanh built from exp so large inputs can't overflow
  let a = abs(v / 15.0);
  let e = exp(-2.0 * a);
  return 15.0 * sign(v) * (1.0 - e) / (1.0 + e);
}
fn finish(i: u32, v: f32) {
  switch p.mode {
    case 1u: { y[i] = y[i] + v; }
    case 2u: { let r = max(v, 0.0); y[i] = r * r; }
    case 3u: { y[i] = softcap(v); }
    default: { y[i] = v; }
  }
}
`;

const MATMUL_BINDINGS = /* wgsl */ `
struct Params { T: u32, N: u32, K: u32, mode: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<u32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
`;

/**
 * One token (generation): y[n] = sum_k x[k] W[n, k]. One workgroup per output row; its 128 threads
 * read the row together (neighbouring threads read neighbouring words, which GPUs fetch fastest),
 * then add up their partial sums. This step is limited by memory speed: every weight is read once.
 */
export const MATVEC = /* wgsl */ `
${MATMUL_BINDINGS}
${BF16}
${EPILOGUE}
var<workgroup> partial: array<f32, 128>;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(num_workgroups) nwg: vec3u,
        @builtin(local_invocation_index) tid: u32) {
  let n = wg.x + wg.y * nwg.x;
  if (n >= p.N) { return; }
  let half = p.K / 2u;
  let row = n * half;
  var acc = 0.0;
  for (var j = tid; j < half; j += 128u) {
    let wv = w[row + j];
    acc += x[2u * j] * bf16lo(wv) + x[2u * j + 1u] * bf16hi(wv);
  }
  partial[tid] = acc;
  workgroupBarrier();
  for (var s = 64u; s > 0u; s >>= 1u) {
    if (tid < s) { partial[tid] += partial[tid + s]; }
    workgroupBarrier();
  }
  if (tid == 0u) { finish(n, partial[0]); }
}
`;

/**
 * Many tokens (reading the prompt): y[t, n] = sum_k x[t, k] W[n, k], tiled. Each workgroup computes
 * a 64-token × 64-output block; it loads 16-wide slices of both into fast shared memory and every
 * thread computes a 4 × 4 patch. Each weight is read once per 64 tokens instead of once per token.
 */
export const GEMM = /* wgsl */ `
${MATMUL_BINDINGS}
${BF16}
${EPILOGUE}
var<workgroup> As: array<array<f32, 16>, 64>;
var<workgroup> Bs: array<array<f32, 16>, 64>;

@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.y * 16u + lid.x;
  let m0 = wg.y * 64u;
  let n0 = wg.x * 64u;
  var acc: array<array<f32, 4>, 4>;
  for (var k0 = 0u; k0 < p.K; k0 += 16u) {
    for (var i = 0u; i < 4u; i++) {
      let idx = tid + i * 256u;
      let r = idx / 16u;
      let c = idx % 16u;
      var v = 0.0;
      if (m0 + r < p.T) { v = x[(m0 + r) * p.K + k0 + c]; }
      As[r][c] = v;
    }
    for (var i = 0u; i < 2u; i++) {
      let idx = tid + i * 256u;
      let r = idx / 8u;
      let c = idx % 8u;
      var wv = 0u;
      if (n0 + r < p.N) { wv = w[((n0 + r) * p.K + k0) / 2u + c]; }
      Bs[r][2u * c] = bf16lo(wv);
      Bs[r][2u * c + 1u] = bf16hi(wv);
    }
    workgroupBarrier();
    for (var k = 0u; k < 16u; k++) {
      var a: array<f32, 4>;
      var b: array<f32, 4>;
      for (var i = 0u; i < 4u; i++) {
        a[i] = As[lid.y * 4u + i][k];
        b[i] = Bs[lid.x * 4u + i][k];
      }
      for (var i = 0u; i < 4u; i++) {
        for (var j = 0u; j < 4u; j++) { acc[i][j] += a[i] * b[j]; }
      }
    }
    workgroupBarrier();
  }
  for (var i = 0u; i < 4u; i++) {
    for (var j = 0u; j < 4u; j++) {
      let m = m0 + lid.y * 4u + i;
      let n = n0 + lid.x * 4u + j;
      if (m < p.T && n < p.N) { finish(m * p.N + n, acc[i][j]); }
    }
  }
}
`;

/**
 * RMSNorm, one workgroup per row: out = v / sqrt(mean(v²) + eps), with no learned scale.
 * Optionally v = x - lam * xm (the "backout" before the output head). Reads rows starting at
 * row0, writes from row 0. eps is float32's machine epsilon, which is what PyTorch uses.
 */
export const RMSNORM = /* wgsl */ `
struct Params { width: u32, row0: u32, sub: u32, lam: f32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> xm: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
var<workgroup> partial: array<f32, 256>;

fn value(i: u32) -> f32 {
  if (p.sub == 1u) { return x[i] - p.lam * xm[i]; }
  return x[i];
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) tid: u32) {
  let src = (p.row0 + wg.x) * p.width;
  let dst = wg.x * p.width;
  var acc = 0.0;
  for (var i = tid; i < p.width; i += 256u) { let v = value(src + i); acc += v * v; }
  partial[tid] = acc;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (tid < s) { partial[tid] += partial[tid + s]; }
    workgroupBarrier();
  }
  let scale = 1.0 / sqrt(partial[0] / f32(p.width) + 1.1920928955078125e-07);
  for (var i = tid; i < p.width; i += 256u) { y[dst + i] = value(src + i) * scale; }
}
`;

/** Residual lambdas: x = a * x + b * x0, element by element. */
export const MIX = /* wgsl */ `
struct Params { n: u32, a: f32, b: f32, _pad: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> x: array<f32>;
@group(0) @binding(2) var<storage, read> x0: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let i = gid.x + gid.y * nwg.x * 256u;
  if (i < p.n) { x[i] = p.a * x[i] + p.b * x0[i]; }
}
`;

/**
 * Value embeddings: v += 3 * sigmoid(gate_w · xn[:12]) * ve, one gate per head.
 * qkv rows are [q | k | v], each C wide; ve arrives as bf16 rows, two per u32.
 */
export const VALUE_EMBED = /* wgsl */ `
struct Params { T: u32, C: u32, headDim: u32, gateIn: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> xn: array<f32>;
@group(0) @binding(2) var<storage, read> gw: array<f32>;
@group(0) @binding(3) var<storage, read> ve: array<u32>;
@group(0) @binding(4) var<storage, read_write> qkv: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let i = gid.x + gid.y * nwg.x * 256u;
  if (i >= p.T * p.C) { return; }
  let t = i / p.C;
  let c = i % p.C;
  let h = c / p.headDim;
  var z = 0.0;
  for (var j = 0u; j < p.gateIn; j++) { z += gw[h * p.gateIn + j] * xn[t * p.C + j]; }
  let gate = 3.0 / (1.0 + exp(-z));
  let packed = ve[i / 2u];
  var e = bf16lo(packed);
  if (i % 2u == 1u) { e = bf16hi(packed); }
  let at = t * 3u * p.C + 2u * p.C + c;
  qkv[at] = qkv[at] + gate * e;
}
${BF16}
`;

/**
 * Rotary embeddings + QK-norm, and writing keys and values into the cache. One thread per
 * (token, head, q/k/v). q and k: rotate each (first half, second half) channel pair by the
 * position's angle, then RMS-normalize over the head and scale by 1.2. q stays in place;
 * k and v go to the cache at position pos + t.
 */
export const ROPE = /* wgsl */ `
struct Params { T: u32, pos: u32, C: u32, nHead: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> qkv: array<f32>;
@group(0) @binding(2) var<storage, read> cosT: array<f32>;
@group(0) @binding(3) var<storage, read> sinT: array<f32>;
@group(0) @binding(4) var<storage, read_write> kCache: array<f32>;
@group(0) @binding(5) var<storage, read_write> vCache: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let id = gid.x;
  if (id >= p.T * p.nHead * 3u) { return; }
  let which = id % 3u;       // 0 = q, 1 = k, 2 = v
  let h = (id / 3u) % p.nHead;
  let t = id / (3u * p.nHead);
  let src = t * 3u * p.C + which * p.C + h * 128u;
  let dst = (p.pos + t) * p.C + h * 128u;
  if (which == 2u) {
    for (var d = 0u; d < 128u; d++) { vCache[dst + d] = qkv[src + d]; }
    return;
  }
  var v: array<f32, 128>;
  var ss = 0.0;
  let row = (p.pos + t) * 64u;
  for (var c = 0u; c < 64u; c++) {
    let x1 = qkv[src + c];
    let x2 = qkv[src + c + 64u];
    let co = cosT[row + c];
    let si = sinT[row + c];
    v[c] = x1 * co - x2 * si;
    v[c + 64u] = x1 * si + x2 * co;
    ss += v[c] * v[c] + v[c + 64u] * v[c + 64u];
  }
  let scale = 1.2 / sqrt(ss / 128.0 + 1.1920928955078125e-07);
  for (var d = 0u; d < 128u; d++) {
    if (which == 0u) { qkv[src + d] = v[d] * scale; } else { kCache[dst + d] = v[d] * scale; }
  }
}
`;

/**
 * Attention for one (token, head) per workgroup. Query at absolute position P = pos + t looks at
 * cached keys j with j <= P and P - j <= window (window < 0: all of them), as in the PyTorch mask.
 * Scores live in shared memory (at most 2,048 keys), then a softmax, then the weighted sum of
 * values, with thread d producing output channel d.
 */
export const ATTENTION = /* wgsl */ `
struct Params { T: u32, pos: u32, C: u32, window: i32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> qkv: array<f32>;
@group(0) @binding(2) var<storage, read> kCache: array<vec4f>;
@group(0) @binding(3) var<storage, read> vCache: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
var<workgroup> q: array<vec4f, 32>;
var<workgroup> scores: array<f32, 2048>;
var<workgroup> red: array<f32, 128>;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) d: u32) {
  let t = wg.x;
  let h = wg.y;
  let P = p.pos + t;
  var lo = 0u;
  if (p.window >= 0 && P > u32(p.window)) { lo = P - u32(p.window); }
  let n = P - lo + 1u;
  let qBase = t * 3u * p.C + h * 128u;
  if (d < 32u) {
    q[d] = vec4f(qkv[qBase + 4u * d], qkv[qBase + 4u * d + 1u], qkv[qBase + 4u * d + 2u], qkv[qBase + 4u * d + 3u]);
  }
  workgroupBarrier();

  let scale = 0.08838834764831845; // 1 / sqrt(128)
  var m = -3.0e38;
  for (var j = d; j < n; j += 128u) {
    let kBase = ((lo + j) * p.C + h * 128u) / 4u;
    var s = 0.0;
    for (var c = 0u; c < 32u; c++) { s += dot(q[c], kCache[kBase + c]); }
    s *= scale;
    scores[j] = s;
    m = max(m, s);
  }
  red[d] = m;
  workgroupBarrier();
  for (var s = 64u; s > 0u; s >>= 1u) {
    if (d < s) { red[d] = max(red[d], red[d + s]); }
    workgroupBarrier();
  }
  let mx = red[0];
  workgroupBarrier();

  var sum = 0.0;
  for (var j = d; j < n; j += 128u) {
    let e = exp(scores[j] - mx);
    scores[j] = e;
    sum += e;
  }
  red[d] = sum;
  workgroupBarrier();
  for (var s = 64u; s > 0u; s >>= 1u) {
    if (d < s) { red[d] += red[d + s]; }
    workgroupBarrier();
  }
  let total = red[0];

  var out = 0.0;
  let vBase = lo * p.C + h * 128u + d;
  for (var j = 0u; j < n; j++) { out += scores[j] * vCache[vBase + j * p.C]; }
  y[t * p.C + h * 128u + d] = out / total;
}
`;

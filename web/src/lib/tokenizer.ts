/**
 * ashLM's tokenizer in TypeScript: the same byte-level BPE as ashlm/tokenizer.py (tiktoken).
 *
 * Encoding text happens in two steps, exactly as in Python:
 *  1. Split the text into chunks with a regex (words, 1-2 digit numbers, punctuation runs, spaces).
 *     Merges never cross chunk borders.
 *  2. Turn each chunk into tokens: if the whole chunk is in the vocabulary, that is one token;
 *     otherwise start from its UTF-8 bytes and repeatedly merge the adjacent pair whose merged
 *     bytes have the lowest rank (= were learned earliest), until no adjacent pair is in the vocab.
 *
 * The vocabulary file (tokenizer.tiktoken) has one line per token: base64(bytes) and its id.
 */

/**
 * The Python split pattern, translated to a JavaScript regex that splits identically:
 *
 *   Python: '(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,2}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+
 *
 * Three differences, each handled:
 *  - `(?i:...)` (case-insensitive group) is spelled out as character classes. Under Unicode case
 *    folding "s" also matches "ſ" (long s, U+017F), so it is included.
 *  - Possessive `?+` and `++` (never give back what they matched) don't exist in JS. Here they
 *    can be dropped without changing any match: in `[^\r\n\p{L}\p{N}]?+\p{L}+`, giving the optional
 *    character back can't help, because what follows must be a letter and that character isn't one;
 *    in `[^\s\p{L}\p{N}]++[\r\n]*`, what follows can match nothing, so nothing is ever given back.
 *  - `\s` differs: JS counts U+FEFF as whitespace and not U+0085; Rust (which ran the Python side)
 *    the reverse. So whitespace is an explicit class with Rust's (Unicode White_Space) members.
 */
const WS = "\\t\\n\\v\\f\\r \\u0085\\u00a0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000";
export const SPLIT_REGEX = new RegExp(
  [
    "'(?:[sSſdDmMtT]|[lL][lL]|[vV][eE]|[rR][eE])",
    "[^\\r\\n\\p{L}\\p{N}]?\\p{L}+",
    "\\p{N}{1,2}",
    ` ?[^${WS}\\p{L}\\p{N}]+[\\r\\n]*`,
    `[${WS}]*[\\r\\n]`,
    `[${WS}]+(?![^${WS}])`,
    `[${WS}]+`,
  ].join("|"),
  "gu",
);

const utf8 = new TextEncoder();

/** Bytes as a string of char codes 0-255: a cheap, exact Map key for a byte sequence. */
function bytesKey(bytes: Uint8Array, start = 0, end = bytes.length): string {
  let s = "";
  for (let i = start; i < end; i++) s += String.fromCharCode(bytes[i]);
  return s;
}

export class Tokenizer {
  /** byte-sequence key -> token id, for the 32,757 ordinary tokens */
  private ranks = new Map<string, number>();
  /** token id -> its bytes (special tokens: their text) */
  private tokenBytes: Uint8Array[] = [];
  readonly special: Record<string, number>;
  private cache = new Map<string, number[]>();

  constructor(tiktokenFile: string, special: Record<string, number>) {
    for (const line of tiktokenFile.split("\n")) {
      if (!line.trim()) continue;
      const [b64, id] = line.split(" ");
      const bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
      this.ranks.set(bytesKey(bytes), Number(id));
      this.tokenBytes[Number(id)] = bytes;
    }
    this.special = special;
    for (const [text, id] of Object.entries(special)) this.tokenBytes[id] = utf8.encode(text);
  }

  get vocabSize(): number {
    return this.tokenBytes.length;
  }

  specialId(token: string): number {
    const id = this.special[token];
    if (id === undefined) throw new Error(`unknown special token ${token}`);
    return id;
  }

  /** Text -> ids. Special-token text inside `text` stays plain text, as in Python's encode_ordinary. */
  encode(text: string): number[] {
    const ids: number[] = [];
    for (const match of text.matchAll(SPLIT_REGEX)) {
      const chunk = match[0];
      let tokens = this.cache.get(chunk);
      if (tokens === undefined) {
        tokens = this.encodeChunk(utf8.encode(chunk));
        if (this.cache.size < 50_000) this.cache.set(chunk, tokens);
      }
      for (const t of tokens) ids.push(t);
    }
    return ids;
  }

  private encodeChunk(bytes: Uint8Array): number[] {
    const whole = this.ranks.get(bytesKey(bytes));
    if (whole !== undefined) return [whole];
    // parts[i] = start offset of part i; part i spans parts[i]..parts[i+1]
    const parts: number[] = [];
    for (let i = 0; i <= bytes.length; i++) parts.push(i);
    const pairRank = (i: number): number =>
      i + 2 < parts.length ? (this.ranks.get(bytesKey(bytes, parts[i], parts[i + 2])) ?? Infinity) : Infinity;
    const ranks = parts.map((_, i) => pairRank(i));
    for (;;) {
      let best = Infinity;
      let at = -1;
      for (let i = 0; i < ranks.length - 1; i++) {
        if (ranks[i] < best) {
          best = ranks[i];
          at = i;
        }
      }
      if (at < 0) break;
      parts.splice(at + 1, 1); // merge part `at` with the next one
      ranks.splice(at + 1, 1);
      ranks[at] = pairRank(at);
      if (at > 0) ranks[at - 1] = pairRank(at - 1);
    }
    const ids: number[] = [];
    for (let i = 0; i + 1 < parts.length; i++) {
      const id = this.ranks.get(bytesKey(bytes, parts[i], parts[i + 1]));
      if (id === undefined) throw new Error("byte missing from vocabulary"); // every single byte is a token
      ids.push(id);
    }
    return ids;
  }

  /** The raw bytes of a sequence of ids (concatenated). */
  bytesOf(ids: number[]): Uint8Array {
    const parts = ids.map((id) => this.tokenBytes[id] ?? new Uint8Array());
    const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
    let o = 0;
    for (const p of parts) {
      out.set(p, o);
      o += p.length;
    }
    return out;
  }

  /** Ids -> text; invalid UTF-8 (e.g. half of an emoji) becomes U+FFFD, like Python's errors="replace". */
  decode(ids: number[]): string {
    return new TextDecoder("utf-8", { ignoreBOM: true }).decode(this.bytesOf(ids)); // keep a leading U+FEFF
  }
}

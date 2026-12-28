/**
 * ashLM's calculator tool, ported from ashlm/engine.py so the browser gives the model the same
 * results Python did in training and evals.
 *
 * The model writes a tiny piece of Python, e.g. 17*23 or "strawberry".count("r"). We never eval it.
 * A hand-written parser accepts only: numbers, + - * / // % **, unary + -, parentheses, and
 * '<text>'.count('<text>'). Anything else (names, calls, lists...) means "no result" (null).
 *
 * Python semantics that plain JavaScript numbers would get wrong, and how they're kept:
 *  - Integers have no size limit in Python (99999999*99999999 is exact): integers are BigInt here.
 *  - int / int is a float; // floors (rounds toward minus infinity); % takes the divisor's sign.
 *  - Results are refused past 100 digits, and powers are checked BEFORE computing them.
 *  - A float result prints as an integer if whole (48/2 -> "24"), else with 10 significant digits
 *    in Python's %g style (1/3 -> "0.3333333333", 1.5e-05 for tiny numbers).
 */

type Num = { kind: "int"; v: bigint } | { kind: "float"; v: number };
type Value = Num | { kind: "str"; v: string };

class Refused extends Error {}

const MAX_DIGITS = 100;
const BIG_LIMIT = 10n ** BigInt(MAX_DIGITS);

function num(v: Value): Num {
  if (v.kind === "str") throw new Refused("not a number");
  if (v.kind === "float" && (!Number.isFinite(v.v) || Math.abs(v.v) >= 1e100)) throw new Refused("too big");
  if (v.kind === "int" && (v.v < 0n ? -v.v : v.v) >= BIG_LIMIT) throw new Refused("too big");
  return v;
}

const toFloat = (n: Num): number => (n.kind === "int" ? Number(n.v) : n.v);
const int = (v: bigint): Num => ({ kind: "int", v });
const float = (v: number): Num => ({ kind: "float", v });

function floorDiv(a: bigint, b: bigint): bigint {
  const q = a / b; // BigInt division truncates toward zero
  return (a % b !== 0n) && ((a < 0n) !== (b < 0n)) ? q - 1n : q;
}

/**
 * Python's float // and %, as CPython computes them (_float_div_mod in floatobject.c). Not simply
 * Math.floor(a / b): 1000 // 0.1 is 9999 in Python, because the stored 0.1 is a hair above 0.1 and
 * Python works from the exact remainder (JS % is the same fmod CPython uses).
 */
function pyFloatDivMod(a: number, b: number): [number, number] {
  let mod = a % b;
  let div = (a - mod) / b;
  if (mod) {
    if ((b < 0) !== (mod < 0)) {
      mod += b;
      div -= 1;
    }
  } else {
    mod = b < 0 ? -0 : 0;
  }
  let floordiv: number;
  if (div) {
    floordiv = Math.floor(div);
    if (div - floordiv > 0.5) floordiv += 1;
  } else {
    floordiv = a / b < 0 || Object.is(a / b, -0) ? -0 : 0;
  }
  return [floordiv, mod];
}

function binary(op: string, x: Num, y: Num): Num {
  if (op === "**") {
    const a = toFloat(x), b = toFloat(y);
    if (Math.abs(b) > 100 || (Math.abs(a) > 1 && b * Math.log10(Math.abs(a)) > MAX_DIGITS)) {
      throw new Refused("power too big");
    }
    if (x.kind === "int" && y.kind === "int") {
      if (y.v >= 0n) return int(x.v ** y.v);
      if (x.v === 0n) throw new Refused("zero to a negative power");
      return float(Math.pow(Number(x.v), Number(y.v)));
    }
    if (a === 0 && b < 0) throw new Refused("zero to a negative power");
    const r = Math.pow(a, b);
    if (Number.isNaN(r)) throw new Refused("complex result"); // (-8)**0.5 is complex in Python
    return float(r);
  }
  if (op === "/") {
    if (toFloat(y) === 0) throw new Refused("division by zero");
    return float(toFloat(x) / toFloat(y));
  }
  if (x.kind === "int" && y.kind === "int") {
    const a = x.v, b = y.v;
    switch (op) {
      case "+": return int(a + b);
      case "-": return int(a - b);
      case "*": return int(a * b);
      case "//": if (b === 0n) throw new Refused("division by zero"); return int(floorDiv(a, b));
      case "%": if (b === 0n) throw new Refused("division by zero"); return int(((a % b) + b) % b);
    }
  }
  const a = toFloat(x), b = toFloat(y);
  switch (op) {
    case "+": return float(a + b);
    case "-": return float(a - b);
    case "*": return float(a * b);
    case "//": if (b === 0) throw new Refused("division by zero"); return float(pyFloatDivMod(a, b)[0]);
    case "%": if (b === 0) throw new Refused("division by zero"); return float(pyFloatDivMod(a, b)[1]);
  }
  throw new Refused(`unknown operator ${op}`);
}

// ----- tokens -----

type Tok = { t: "num"; v: Num } | { t: "str"; v: string } | { t: "op"; v: string } | { t: "name"; v: string };

const NUMBER = new RegExp(
  "^(?:" +
    [
      "0[xX](?:_?[0-9a-fA-F])+", "0[oO](?:_?[0-7])+", "0[bB](?:_?[01])+",
      // floats: 1.5, .5, 5., with an optional exponent; or digits with an exponent
      "(?:\\d(?:_?\\d)*)?\\.\\d(?:_?\\d)*(?:[eE][+-]?\\d(?:_?\\d)*)?",
      "\\d(?:_?\\d)*\\.(?:[eE][+-]?\\d(?:_?\\d)*)?",
      "\\d(?:_?\\d)*[eE][+-]?\\d(?:_?\\d)*",
      "\\d(?:_?\\d)*",
    ].join("|") +
    ")",
);

function parseNumber(text: string): Num {
  const clean = text.replace(/_/g, "");
  if (/^0[xXoObB]/.test(clean)) return int(BigInt(clean.toLowerCase()));
  if (/[.eE]/.test(clean)) return float(Number(clean));
  if (/^0+[1-9]/.test(clean)) throw new Refused("leading zeros"); // 007 is a SyntaxError in Python 3
  return int(BigInt(clean));
}

const ESCAPES: Record<string, string> = { "\\": "\\", "'": "'", '"': '"', n: "\n", t: "\t", r: "\r", a: "\x07",
  b: "\b", f: "\f", v: "\v", "\n": "" };

function readString(src: string, i: number, raw = false): [string, number] {
  const quote = src[i];
  if (src.startsWith(quote.repeat(3), i)) throw new Refused("triple-quoted string");
  let out = "";
  for (let j = i + 1; j < src.length; j++) {
    const c = src[j];
    if (c === quote) return [out, j + 1];
    if (c === "\n") break;
    if (c !== "\\") { out += c; continue; }
    const e = src[++j];
    if (e === undefined) break;
    if (raw) { out += "\\" + e; continue; } // raw strings keep backslashes (but \' still doesn't end it)
    if (e in ESCAPES) out += ESCAPES[e];
    else if (/[0-7]/.test(e)) {
      const m = /^[0-7]{1,3}/.exec(src.slice(j))![0];
      out += String.fromCodePoint(parseInt(m, 8)); j += m.length - 1;
    } else if (e === "x" || e === "u" || e === "U") {
      const n = { x: 2, u: 4, U: 8 }[e];
      const hex = src.slice(j + 1, j + 1 + n);
      if (!new RegExp(`^[0-9a-fA-F]{${n}}$`).test(hex)) throw new Refused("bad escape");
      const cp = parseInt(hex, 16);
      if (cp > 0x10ffff) throw new Refused("bad escape");
      out += String.fromCodePoint(cp); j += n;
    } else if (e === "N") throw new Refused("named escape");
    else out += "\\" + e; // unknown escapes keep the backslash, as in Python
  }
  throw new Refused("unterminated string");
}

function tokenize(src: string): Tok[] {
  const toks: Tok[] = [];
  let depth = 0;
  for (let i = 0; i < src.length; ) {
    const c = src[i];
    if (c === " " || c === "\t" || c === "\f" || (c === "\n" && depth > 0)) { i++; continue; }
    if (c === "#") { // a comment runs to the end of the line
      const end = src.indexOf("\n", i);
      i = end < 0 ? src.length : end; continue;
    }
    if (c === "'" || c === '"') {
      const [s, j] = readString(src, i);
      toks.push({ t: "str", v: s }); i = j; continue;
    }
    const m = NUMBER.exec(src.slice(i));
    if (m && (/\d/.test(c) || (c === "." && /\d/.test(src[i + 1] ?? "")))) {
      const after = src[i + m[0].length] ?? "";
      if (/[\w.]/.test(after)) throw new Refused("bad number"); // 1j (complex), 1x, 1.2.3
      toks.push({ t: "num", v: parseNumber(m[0]) }); i += m[0].length; continue;
    }
    const prefix = /^([uUrR])(['"])/.exec(src.slice(i));
    if (prefix) {
      const [s, j] = readString(src, i + 1, /[rR]/.test(prefix[1]));
      toks.push({ t: "str", v: s }); i = j; continue;
    }
    const name = /^[A-Za-z_]\w*/.exec(src.slice(i));
    if (name) { toks.push({ t: "name", v: name[0] }); i += name[0].length; continue; }
    const op = ["**", "//", "+", "-", "*", "/", "%", "(", ")", "."].find((o) => src.startsWith(o, i));
    if (!op) throw new Refused(`unexpected ${c}`);
    if (op === "(") depth++;
    if (op === ")") depth--;
    toks.push({ t: "op", v: op }); i += op.length;
  }
  return toks;
}

// ----- parser: Python's precedence -----
//   expr   := term (('+' | '-') term)*
//   term   := factor (('*' | '/' | '//' | '%') factor)*
//   factor := ('+' | '-') factor | power
//   power  := primary ['**' factor]          (so -2**2 = -4 and 2**-1 = 0.5)
//   primary:= atom ['.' 'count' '(' atom ')']
//   atom   := number | string | '(' expr ')'

class Parser {
  private i = 0;
  private toks: Tok[];
  constructor(toks: Tok[]) {
    this.toks = toks;
  }

  private peek(): Tok | undefined { return this.toks[this.i]; }
  private isOp(...ops: string[]): boolean { const t = this.peek(); return t?.t === "op" && ops.includes(t.v); }
  private expect(op: string) { if (!this.isOp(op)) throw new Refused(`expected ${op}`); this.i++; }

  parse(): Value {
    const v = this.expr();
    if (this.i !== this.toks.length) throw new Refused("trailing input");
    return v;
  }

  private expr(): Value {
    let v = this.term();
    while (this.isOp("+", "-")) {
      const op = (this.toks[this.i++] as { v: string }).v;
      v = num(binary(op, num(v), num(this.term())));
    }
    return v;
  }

  private term(): Value {
    let v = this.factor();
    while (this.isOp("*", "/", "//", "%")) {
      const op = (this.toks[this.i++] as { v: string }).v;
      v = num(binary(op, num(v), num(this.factor())));
    }
    return v;
  }

  private factor(): Value {
    if (this.isOp("+", "-")) {
      const op = (this.toks[this.i++] as { v: string }).v;
      const v = num(this.factor());
      if (op === "+") return num(v);
      return num(v.kind === "int" ? int(-v.v) : float(-v.v));
    }
    return this.power();
  }

  private power(): Value {
    const base = this.primary();
    if (this.isOp("**")) {
      this.i++;
      return num(binary("**", num(base), num(this.factor())));
    }
    return base;
  }

  private primary(): Value {
    const v = this.atom();
    if (this.isOp(".")) {
      this.i++;
      const name = this.peek();
      if (name?.t !== "name" || name.v !== "count" || v.kind !== "str") throw new Refused("only '...'.count('...')");
      this.i++;
      this.expect("(");
      const arg = this.atom();
      this.expect(")");
      if (arg.kind !== "str") throw new Refused("count needs a string");
      return int(BigInt(countSubstring(v.v, arg.v)));
    }
    return v;
  }

  private atom(): Value {
    const t = this.toks[this.i++];
    if (!t) throw new Refused("unexpected end");
    if (t.t === "num") return num(t.v);
    if (t.t === "str") {
      let text = t.v;
      while (this.peek()?.t === "str") text += (this.toks[this.i++] as { v: string }).v; // 'a' 'b' == 'ab'
      return { kind: "str", v: text };
    }
    if (t.t === "op" && t.v === "(") {
      const v = this.expr();
      this.expect(")");
      return v;
    }
    throw new Refused(`not allowed: ${t.v}`);
  }
}

/** Python's str.count: non-overlapping occurrences; the empty string occurs len+1 times. */
function countSubstring(s: string, sub: string): number {
  if (sub === "") return [...s].length + 1;
  return s.split(sub).length - 1;
}

/** The exact decimal value of a finite double: digits (no sign) and the power of ten of the last digit. */
function exactDecimal(v: number): { digits: string; exp10: number } {
  const view = new DataView(new ArrayBuffer(8));
  view.setFloat64(0, Math.abs(v));
  const bits = view.getBigUint64(0);
  const rawExp = Number((bits >> 52n) & 0x7ffn);
  let mantissa = bits & ((1n << 52n) - 1n);
  let exp2 = rawExp - 1075; // value = mantissa * 2^exp2
  if (rawExp === 0) exp2 = -1074; // subnormal
  else mantissa |= 1n << 52n;
  if (mantissa === 0n) return { digits: "0", exp10: 0 };
  if (exp2 >= 0) return { digits: (mantissa << BigInt(exp2)).toString(), exp10: 0 };
  // m / 2^k = m * 5^k / 10^k: exact, because 10^k = 2^k * 5^k
  return { digits: (mantissa * 5n ** BigInt(-exp2)).toString(), exp10: exp2 };
}

/**
 * Python's f"{v:.10g}": 10 significant digits, trailing zeros dropped, exponent form when the
 * exponent is below -4 or at least 10. Rounds the number's EXACT value, ties to even, as Python
 * does (JavaScript's toExponential rounds ties up: 0.5**15 would end in ...813 instead of ...812).
 */
export function formatG10(v: number): string {
  if (v === 0) return Object.is(v, -0) ? "-0" : "0";
  const sign = v < 0 ? "-" : "";
  const { digits, exp10 } = exactDecimal(v);
  let kept = digits.slice(0, 10);
  let exp = digits.length - 1 + exp10; // power of ten of the first digit
  if (digits.length > 10) {
    const rest = digits.slice(10);
    const firstDropped = rest[0];
    const exactlyHalf = firstDropped === "5" && /^0*$/.test(rest.slice(1));
    const roundUp = firstDropped > "5" || (firstDropped === "5" && (!exactlyHalf || Number(kept[9]) % 2 === 1));
    if (roundUp) {
      const bumped = (BigInt(kept) + 1n).toString();
      if (bumped.length > 10) exp += 1; // 9999999999 -> 10000000000
      kept = bumped.slice(0, 10);
    }
  }
  kept = kept.replace(/0+$/, "") || "0";
  if (exp < -4 || exp >= 10) {
    const mant = kept.length > 1 ? `${kept[0]}.${kept.slice(1)}` : kept;
    return `${sign}${mant}e${exp < 0 ? "-" : "+"}${String(Math.abs(exp)).padStart(2, "0")}`;
  }
  if (exp < 0) return `${sign}0.${"0".repeat(-exp - 1)}${kept}`;
  const whole = kept.slice(0, exp + 1).padEnd(exp + 1, "0");
  const frac = kept.slice(exp + 1);
  return `${sign}${whole}${frac ? "." + frac : ""}`;
}

function format(v: Value): string {
  if (v.kind === "str") throw new Refused("a string is not a result");
  if (v.kind === "int") return v.v.toString();
  if (Number.isInteger(v.v)) return BigInt(v.v).toString(); // 48/2 -> "24", -0.0 -> "0"
  return formatG10(v.v);
}

/** The result as text, or null if the expression is invalid or not allowed. */
export function calculator(expr: string): string | null {
  if ([...expr].length > 1000) return null;
  try {
    const stripped = expr.replace(/^[\s]+|[\s]+$/g, "");
    return format(new Parser(tokenize(stripped)).parse());
  } catch (e) {
    if (e instanceof Refused || e instanceof SyntaxError || e instanceof RangeError) return null;
    throw e;
  }
}

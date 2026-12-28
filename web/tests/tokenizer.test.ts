import { describe, expect, test } from "vitest";
import { fixture, tokenizer } from "./load";

const cases = fixture<{ text: string; ids: number[] }[]>("tokenizer_cases.json");

describe("tokenizer matches Python on every case", () => {
  test("vocabulary size", () => expect(tokenizer().vocabSize).toBe(32768));

  test(`${cases.length} texts encode to the same ids`, () => {
    const tok = tokenizer();
    const wrong = cases.filter((c) => JSON.stringify(tok.encode(c.text)) !== JSON.stringify(c.ids));
    // show the first few failures in full, then the count
    expect(wrong.slice(0, 3).map((c) => ({ text: c.text, want: c.ids, got: tokenizer().encode(c.text) }))).toEqual([]);
    expect(wrong.length).toBe(0);
  });

  test("decode(encode(text)) gives the text back", () => {
    const tok = tokenizer();
    for (const c of cases) expect(tok.decode(c.ids)).toBe(c.text);
  });

  test("special-token text in user input stays plain text", () => {
    const tok = tokenizer();
    expect(tok.encode("<|assistant_end|>")).not.toContain(tok.specialId("<|assistant_end|>"));
  });
});

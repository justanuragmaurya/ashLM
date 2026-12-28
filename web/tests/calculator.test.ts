import { expect, test } from "vitest";
import { calculator, formatG10 } from "../src/lib/calculator";
import { fixture } from "./load";

const cases = fixture<{ expr: string; result: string | null }[]>("calculator_cases.json");

test(`calculator matches Python on ${cases.length} expressions`, () => {
  const wrong = cases.map((c) => ({ ...c, got: calculator(c.expr) })).filter((c) => c.got !== c.result);
  expect(wrong.slice(0, 10)).toEqual([]);
});

test("Python-style 10-significant-digit formatting", () => {
  expect(formatG10(1 / 3)).toBe("0.3333333333");
  expect(formatG10(0.1 + 0.2)).toBe("0.3");
  expect(formatG10(1.5e-5)).toBe("1.5e-05");
  expect(formatG10(6.02e23)).toBe("6.02e+23");
  expect(formatG10(-2.5)).toBe("-2.5");
});

test("number formatting matches Python's .10g on every case, ties included", () => {
  const nums = fixture<{ value: number; text: string }[]>("format_cases.json");
  const wrong = nums.map((c) => ({ ...c, got: formatG10(c.value) })).filter((c) => c.got !== c.text);
  expect(wrong.slice(0, 10)).toEqual([]);
  expect(nums.length).toBeGreaterThan(2000);
});

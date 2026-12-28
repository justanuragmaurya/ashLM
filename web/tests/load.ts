import { readFileSync } from "node:fs";
import { join } from "node:path";
import { Tokenizer } from "../src/lib/tokenizer";

const dir = join(import.meta.dirname, "fixtures");
export const fixture = <T>(name: string): T => JSON.parse(readFileSync(join(dir, name), "utf8")) as T;

let tok: Tokenizer | undefined;
export function tokenizer(): Tokenizer {
  tok ??= new Tokenizer(readFileSync(join(dir, "tokenizer.tiktoken"), "utf8"), fixture("special_tokens.json"));
  return tok;
}

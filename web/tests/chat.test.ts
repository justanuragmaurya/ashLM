import { expect, test } from "vitest";
import { renderPrompt, type Message } from "../src/lib/chat";
import { fixture, tokenizer } from "./load";

const cases = fixture<{ messages: Message[]; ids: number[] }[]>("chat_cases.json");

test.each(cases.map((c, i) => [i, c] as const))("conversation %i renders like Python", (_, c) => {
  expect(renderPrompt(tokenizer(), c.messages)).toEqual(c.ids);
});

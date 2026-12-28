/**
 * The chat format, ported from ashlm/chat.py: how a conversation becomes the tokens ashLM reads.
 *
 *   <|bos|> <|user_start|> question <|user_end|> <|assistant_start|> answer ... <|assistant_end|>
 *
 * An assistant reply is stored as parts, so a past answer that used the calculator is shown to the
 * model again exactly as it was produced:
 *   text <|python_start|> 17*23 <|python_end|> <|output_start|> 391 <|output_end|> text
 */

import type { Tokenizer } from "./tokenizer";

export type AssistantPart = { type: "text" | "python" | "python_output"; text: string };
export type Message =
  | { role: "system"; content: string }
  | { role: "user"; content: string }
  | { role: "assistant"; content: string | AssistantPart[] };

/** Our format has no system role: a leading system message is folded into the first user message. */
function mergeSystem(messages: Message[]): Message[] {
  if (messages.length === 0 || messages[0].role !== "system") return messages;
  const [system, first, ...rest] = messages;
  if (!first || first.role !== "user") throw new Error("a system message must precede a user message");
  return [{ role: "user", content: `${system.content}\n\n${first.content}` }, ...rest];
}

export function render(tok: Tokenizer, messages: Message[]): number[] {
  const s = (name: string) => tok.specialId(`<|${name}|>`);
  const ids: number[] = [s("bos")];
  mergeSystem(messages).forEach((m, i) => {
    const expected = i % 2 === 0 ? "user" : "assistant";
    if (m.role !== expected) throw new Error(`message ${i} is from ${m.role}, expected ${expected}`);
    if (m.role === "user") {
      ids.push(s("user_start"), ...tok.encode(m.content), s("user_end"));
      return;
    }
    if (m.role !== "assistant") return;
    ids.push(s("assistant_start"));
    const parts: AssistantPart[] = typeof m.content === "string" ? [{ type: "text", text: m.content }] : m.content;
    for (const part of parts) {
      const text = tok.encode(part.text);
      if (part.type === "text") ids.push(...text);
      else if (part.type === "python") ids.push(s("python_start"), ...text, s("python_end"));
      else ids.push(s("output_start"), ...text, s("output_end"));
    }
    ids.push(s("assistant_end"));
  });
  return ids;
}

/** Tokens asking for ashLM's next reply: the conversation, then <|assistant_start|>. */
export function renderPrompt(tok: Tokenizer, messages: Message[]): number[] {
  const history = messages.length && messages[messages.length - 1].role === "assistant" ? messages.slice(0, -1) : messages;
  return [...render(tok, history), tok.specialId("<|assistant_start|>")];
}

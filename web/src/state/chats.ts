/**
 * Conversations, saved in the browser's localStorage (they never leave this device).
 *
 * localStorage holds about 5 MB per site, which is thousands of messages. Assistant replies are
 * stored as parts (text / calculator call / calculator result), so when a chat continues, the
 * model sees its earlier answers exactly as it produced them.
 */

import type { AssistantPart, Message } from "../lib/chat";

export type Chat = { id: string; title: string; created: number; updated: number; messages: Message[] };

const KEY = "ashlm.chats.v1";

export function loadChats(): Chat[] {
  try {
    const raw = localStorage.getItem(KEY);
    const chats = raw ? (JSON.parse(raw) as Chat[]) : [];
    return Array.isArray(chats) ? chats : [];
  } catch {
    return []; // unreadable data: start fresh rather than break the app
  }
}

export function saveChats(chats: Chat[]): boolean {
  try {
    localStorage.setItem(KEY, JSON.stringify(chats));
    return true;
  } catch {
    return false; // storage full or disabled (private browsing): keep working in memory
  }
}

export function newChat(): Chat {
  const now = Date.now();
  return { id: crypto.randomUUID(), title: "New chat", created: now, updated: now, messages: [] };
}

export function titleFrom(text: string): string {
  const line = text.trim().split("\n")[0].replace(/\s+/g, " ");
  return line.length > 48 ? line.slice(0, 45).trimEnd() + "…" : line || "New chat";
}

export function partsOf(m: Message): AssistantPart[] {
  if (m.role !== "assistant") return [];
  return typeof m.content === "string" ? [{ type: "text", text: m.content }] : m.content;
}

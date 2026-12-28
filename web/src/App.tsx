import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import "./App.css";
import { Composer } from "./components/Composer";
import { SidebarIcon } from "./components/Icons";
import { MessageView } from "./components/MessageView";
import { ModelPanel } from "./components/ModelPanel";
import { Sidebar } from "./components/Sidebar";
import type { AssistantPart, Message } from "./lib/chat";
import { loadChats, newChat, saveChats, titleFrom, type Chat } from "./state/chats";
import { engine, useEngine } from "./state/engine";

const SUGGESTIONS = ["What is 17 * 23?", "How many r's are in strawberry?", "Who are you?", "Why is the sky blue?"];
const NOTES: Record<string, string> = {
  aborted: "Stopped.",
  max_tokens: "Stopped at the length limit.",
  context_full: "ashLM's memory (2,048 tokens) is full. Start a new chat to continue.",
  too_long: "That message is too long for ashLM's 2,048-token memory.",
};

type Streaming = { chatId: string; parts: AssistantPart[] };

export default function App() {
  const status = useEngine();
  const [chats, setChats] = useState<Chat[]>(loadChats);
  const [activeId, setActiveId] = useState<string | null>(() => localStorage.getItem("ashlm.active"));
  const [sidebarOpen, setSidebarOpen] = useState(() => window.innerWidth > 800);
  const [streaming, setStreaming] = useState<Streaming | null>(null);
  const [notes, setNotes] = useState<Record<string, string>>({}); // "chatId:messageIndex" -> note
  const abort = useRef<AbortController | null>(null);
  const scroller = useRef<HTMLDivElement>(null);
  const stick = useRef(true); // keep scrolled to the bottom while the user hasn't scrolled up

  const active = chats.find((c) => c.id === activeId) ?? null;
  const ready = status.kind === "ready";

  useEffect(() => { saveChats(chats); }, [chats]);
  useEffect(() => { if (activeId) localStorage.setItem("ashlm.active", activeId); else localStorage.removeItem("ashlm.active"); }, [activeId]);
  useEffect(() => { if (localStorage.getItem("ashlm.autoload") === "1") void engine.load(); }, []);
  useLayoutEffect(() => {
    const el = scroller.current;
    if (el && stick.current) el.scrollTop = el.scrollHeight;
  }, [active?.messages.length, streaming, activeId]);

  const update = (id: string, fn: (c: Chat) => Chat) => setChats((cs) => cs.map((c) => (c.id === id ? fn(c) : c)));

  const runReply = useCallback(async (chatId: string, messages: Message[]) => {
    const controller = new AbortController();
    abort.current = controller;
    stick.current = true;
    setStreaming({ chatId, parts: [] });
    let parts: AssistantPart[] = [];
    let reason: string;
    try {
      reason = await engine.reply(messages, { temperature: 0.6, maxTokens: 1024, signal: controller.signal }, (p) => {
        parts = p;
        setStreaming({ chatId, parts: p });
      });
    } catch (e) {
      reason = "error";
      parts = [...parts, { type: "text", text: `\n[error: ${e instanceof Error ? e.message : String(e)}]` }];
    }
    const index = messages.length;
    if (parts.length || reason !== "too_long") {
      update(chatId, (c) => ({ ...c, updated: Date.now(), messages: [...messages, { role: "assistant", content: parts }] }));
    }
    if (NOTES[reason]) setNotes((n) => ({ ...n, [`${chatId}:${index}`]: NOTES[reason] }));
    setStreaming(null);
    abort.current = null;
  }, []);

  const send = (text: string) => {
    let chat = active;
    if (!chat) {
      chat = newChat();
      const created = chat;
      setChats((cs) => [created, ...cs]);
      setActiveId(created.id);
    }
    const messages: Message[] = [...chat.messages, { role: "user", content: text }];
    const title = chat.messages.length === 0 ? titleFrom(text) : chat.title;
    const id = chat.id;
    setChats((cs) => cs.map((c) => (c.id === id ? { ...c, title, updated: Date.now(), messages } : c)));
    void runReply(id, messages);
  };

  const retry = () => {
    if (!active || streaming) return;
    const messages = active.messages.slice(0, -1);
    update(active.id, (c) => ({ ...c, messages }));
    void runReply(active.id, messages);
  };

  const remove = (id: string) => {
    const chat = chats.find((c) => c.id === id);
    if (!chat || !window.confirm(`Delete "${chat.title}"? This can't be undone.`)) return;
    if (streaming?.chatId === id) abort.current?.abort();
    setChats((cs) => cs.filter((c) => c.id !== id));
    if (activeId === id) setActiveId(null);
  };

  const isStreamingHere = streaming !== null && streaming.chatId === active?.id;
  const messages = active?.messages ?? [];
  const showPanel = !ready && messages.length === 0;

  return (
    <div className={sidebarOpen ? "app" : "app sidebar-closed"}>
      {sidebarOpen && (
        <Sidebar chats={chats} activeId={activeId} status={status} onSelect={(id) => { setActiveId(id); if (window.innerWidth <= 800) setSidebarOpen(false); }}
          onNew={() => setActiveId(null)} onDelete={remove} onClose={() => setSidebarOpen(false)} />
      )}
      <main className="main">
        <header className="topbar">
          {!sidebarOpen && (
            <button className="icon-btn" onClick={() => setSidebarOpen(true)} title="Open sidebar" aria-label="Open sidebar"><SidebarIcon /></button>
          )}
          <div className="topbar-title">{active?.title ?? "New chat"}</div>
        </header>

        <div className="scroll" ref={scroller} onScroll={(e) => {
          const el = e.currentTarget;
          stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
        }}>
          {showPanel ? <ModelPanel status={status} /> : (
            <div className="thread">
              {messages.length === 0 && !isStreamingHere && (
                <div className="welcome">
                  <h2>What can I help with?</h2>
                  <div className="suggestions">
                    {SUGGESTIONS.map((s) => <button key={s} className="chip" onClick={() => send(s)} disabled={!ready || !!streaming}>{s}</button>)}
                  </div>
                </div>
              )}
              {messages.map((m, i) => (
                <MessageView key={i} message={m} isLast={i === messages.length - 1 && ready && !streaming}
                  onRetry={retry} note={active ? notes[`${active.id}:${i}`] : undefined} />
              ))}
              {isStreamingHere && <MessageView message={{ role: "assistant", content: streaming.parts }} streaming />}
            </div>
          )}
        </div>

        <div className="bottom">
          {!ready && messages.length > 0 && (
            <div className="load-banner">
              {status.kind === "loading" ? `Loading ashLM… ${Math.floor((100 * status.loaded) / Math.max(1, status.total))}%`
                : status.kind === "unsupported" ? status.reason
                : <>The model isn't loaded. <button className="link" onClick={() => engine.load()}>Load ashLM (3.4 GB)</button></>}
            </div>
          )}
          <Composer disabled={!ready} busy={streaming !== null}
            placeholder={ready ? "Message ashLM" : "Load the model to start chatting"}
            onSend={send} onStop={() => abort.current?.abort()} />
          <div className="disclaimer">ashLM is a small model and makes mistakes. It runs on your GPU; chats stay in this browser.</div>
        </div>
      </main>
    </div>
  );
}

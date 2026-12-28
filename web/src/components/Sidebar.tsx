import { useMemo, useState } from "react";
import type { Chat } from "../state/chats";
import type { EngineStatus } from "../state/engine";
import { ChipIcon, Logo, PlusIcon, SearchIcon, SidebarIcon, TrashIcon } from "./Icons";

type Props = {
  chats: Chat[];
  activeId: string | null;
  status: EngineStatus;
  onSelect: (id: string) => void;
  onNew: () => void;
  onDelete: (id: string) => void;
  onClose: () => void;
};

function statusLine(s: EngineStatus): string {
  switch (s.kind) {
    case "ready": return "Running on your GPU";
    case "loading": return s.stage === "gpu" ? "Moving weights to the GPU…"
      : s.total === 0 ? "Connecting…" : `Downloading ${Math.floor((100 * s.loaded) / s.total)}%`;
    case "unsupported": return "WebGPU not available";
    case "error": return "Failed to load";
    default: return "Not loaded";
  }
}

export function Sidebar({ chats, activeId, status, onSelect, onNew, onDelete, onClose }: Props) {
  const [query, setQuery] = useState("");
  const [searching, setSearching] = useState(false);
  const shown = useMemo(() => {
    const q = query.trim().toLowerCase();
    const sorted = [...chats].sort((a, b) => b.updated - a.updated);
    if (!q) return sorted;
    return sorted.filter((c) => c.title.toLowerCase().includes(q) || c.messages.some((m) =>
      (typeof m.content === "string" ? m.content : m.content.map((p) => p.text).join(" ")).toLowerCase().includes(q)));
  }, [chats, query]);

  return (
    <aside className="sidebar">
      <div className="sidebar-top">
        <div className="brand"><Logo /> <span>ashLM</span></div>
        <button className="icon-btn" onClick={onClose} title="Close sidebar" aria-label="Close sidebar"><SidebarIcon /></button>
      </div>
      <nav className="sidebar-actions">
        <button className="nav-item" onClick={onNew}><PlusIcon /> New chat</button>
        {searching ? (
          <div className="nav-item search">
            <SearchIcon />
            <input autoFocus value={query} placeholder="Search chats" onChange={(e) => setQuery(e.target.value)}
              onKeyDown={(e) => e.key === "Escape" && (setQuery(""), setSearching(false))}
              onBlur={() => !query && setSearching(false)} />
          </div>
        ) : (
          <button className="nav-item" onClick={() => setSearching(true)}><SearchIcon /> Search</button>
        )}
      </nav>
      <div className="section-label">Chats</div>
      <ul className="chat-list">
        {shown.map((c) => (
          <li key={c.id} className={c.id === activeId ? "chat-item active" : "chat-item"}>
            <button className="chat-title" onClick={() => onSelect(c.id)} title={c.title}>{c.title}</button>
            <button className="icon-btn delete" onClick={() => onDelete(c.id)} title="Delete chat" aria-label={`Delete ${c.title}`}>
              <TrashIcon />
            </button>
          </li>
        ))}
        {shown.length === 0 && <li className="empty-list">{query ? "No matching chats" : "No chats yet"}</li>}
      </ul>
      <div className="sidebar-footer">
        <ChipIcon />
        <div>
          <div className="footer-title">ashLM · 1.7B</div>
          <div className={`footer-sub status-${status.kind}`}>{statusLine(status)}</div>
        </div>
      </div>
    </aside>
  );
}

import { useState } from "react";
import type { AssistantPart, Message } from "../lib/chat";
import { partsOf } from "../state/chats";
import { CalcIcon, CopyIcon, RetryIcon } from "./Icons";
import { Markdown, type Inline } from "./Markdown";

/** A calculator call and its result, shown as one small line instead of raw tokens. */
function CalcCall({ expr, result }: { expr: string; result: string | null }) {
  return (
    <span className="calc">
      <CalcIcon /> <code>{expr.trim()}</code>
      {result === null ? <span className="calc-none"> → no result</span> : <> = <strong>{result}</strong></>}
    </span>
  );
}

function AssistantBody({ parts, streaming }: { parts: AssistantPart[]; streaming: boolean }) {
  const items: Inline[] = [];
  for (let i = 0; i < parts.length; i++) {
    const p = parts[i];
    if (p.type === "text") {
      items.push({ kind: "text", text: p.text });
    } else if (p.type === "python") {
      const next = parts[i + 1];
      const hasResult = next?.type === "python_output";
      const pending = streaming && i >= parts.length - (hasResult ? 2 : 1);
      items.push({ kind: "node", node: <CalcCall expr={p.text} result={hasResult ? next.text : pending ? "…" : null} /> });
      if (hasResult) i++;
    }
  }
  return (
    <div className="assistant-text">
      <Markdown items={items} tail={streaming ? <span className="cursor" aria-hidden="true" /> : null} />
    </div>
  );
}

type Props = { message: Message; streaming?: boolean; isLast?: boolean; onRetry?: () => void; note?: string };

export function MessageView({ message, streaming = false, isLast = false, onRetry, note }: Props) {
  const [copied, setCopied] = useState(false);
  if (message.role === "user") {
    return <div className="msg user"><div className="bubble">{message.content}</div></div>;
  }
  if (message.role !== "assistant") return null;
  const parts = partsOf(message);
  const plain = parts.filter((p) => p.type === "text").map((p) => p.text).join("").trim();
  const copy = async () => {
    await navigator.clipboard.writeText(plain);
    setCopied(true);
    setTimeout(() => setCopied(false), 1200);
  };
  return (
    <div className="msg assistant">
      <AssistantBody parts={parts} streaming={streaming} />
      {note && <div className="note">{note}</div>}
      {!streaming && (
        <div className="msg-actions">
          <button className="icon-btn" onClick={copy} title="Copy" aria-label="Copy reply"><CopyIcon /></button>
          {copied && <span className="copied">Copied</span>}
          {isLast && onRetry && (
            <button className="icon-btn" onClick={onRetry} title="Write a new reply" aria-label="Retry"><RetryIcon /></button>
          )}
        </div>
      )}
    </div>
  );
}

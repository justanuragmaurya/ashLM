import { useEffect, useRef, useState } from "react";
import { ArrowUpIcon, StopIcon } from "./Icons";

type Props = { disabled: boolean; busy: boolean; placeholder: string; onSend: (text: string) => void; onStop: () => void };

export function Composer({ disabled, busy, placeholder, onSend, onStop }: Props) {
  const [text, setText] = useState("");
  const ref = useRef<HTMLTextAreaElement>(null);
  useEffect(() => { // grow with the text, up to a limit
    const el = ref.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = Math.min(el.scrollHeight, 220) + "px";
  }, [text]);
  useEffect(() => { if (!disabled && !busy) ref.current?.focus(); }, [disabled, busy]);

  const send = () => {
    if (disabled || busy || !text.trim()) return;
    onSend(text.trim());
    setText("");
  };
  return (
    <div className="composer">
      <textarea ref={ref} rows={1} value={text} placeholder={placeholder} disabled={disabled}
        onChange={(e) => setText(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); send(); }
        }} />
      {busy ? (
        <button className="send stop" onClick={onStop} title="Stop" aria-label="Stop"><StopIcon /></button>
      ) : (
        <button className="send" onClick={send} disabled={disabled || !text.trim()} title="Send (Enter)" aria-label="Send">
          <ArrowUpIcon />
        </button>
      )}
    </div>
  );
}

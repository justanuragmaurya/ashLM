/**
 * Just enough Markdown for ashLM's replies: **bold**, *italic*, `code`, ``` code blocks ```,
 * # headings, and "-", "*" or "1." list lines. Built from React elements (never raw HTML), so
 * nothing the model writes can inject markup into the page.
 *
 * A reply is a stream of text and calculator calls; calls stay inline, inside the line where the
 * model made them.
 */

import type { ReactNode } from "react";

export type Inline = { kind: "text"; text: string } | { kind: "node"; node: ReactNode };

const INLINE = /(\*\*[^*\n]+\*\*|`[^`\n]+`|\*[^*\s][^*\n]*\*|_[^_\s][^_\n]*_)/g;

function inline(text: string, key: string): ReactNode[] {
  return text.split(INLINE).map((piece, i) => {
    const k = `${key}-${i}`;
    if (piece.startsWith("**") && piece.endsWith("**") && piece.length > 4) return <strong key={k}>{piece.slice(2, -2)}</strong>;
    if (piece.startsWith("`") && piece.endsWith("`") && piece.length > 2) return <code key={k} className="md-code">{piece.slice(1, -1)}</code>;
    if (/^([*_]).+\1$/.test(piece) && piece.length > 2) return <em key={k}>{piece.slice(1, -1)}</em>;
    return piece;
  });
}

/** Split the stream into lines (calculator nodes stay on the line they appeared in). */
function lines(items: Inline[]): Inline[][] {
  const out: Inline[][] = [[]];
  for (const item of items) {
    if (item.kind === "node") { out[out.length - 1].push(item); continue; }
    item.text.split("\n").forEach((piece, i) => {
      if (i > 0) out.push([]);
      if (piece) out[out.length - 1].push({ kind: "text", text: piece });
    });
  }
  return out;
}

export function Markdown({ items, tail }: { items: Inline[]; tail?: ReactNode }) {
  const blocks: ReactNode[] = [];
  let code: string[] | null = null;
  const all = lines(items);
  all.forEach((line, n) => {
    const text = line.map((p) => (p.kind === "text" ? p.text : "")).join("");
    const isLast = n === all.length - 1;
    if (/^\s*```/.test(text)) {
      if (code) { blocks.push(<pre key={n} className="md-pre"><code>{code.join("\n")}</code></pre>); code = null; }
      else code = [];
      return;
    }
    if (code) { code.push(text); if (isLast) blocks.push(<pre key={n} className="md-pre"><code>{code.join("\n")}</code>{tail}</pre>); return; }

    const render = (strip: RegExp) => {
      let first = true;
      return line.map((p, i) => {
        if (p.kind === "node") return <span key={i}>{p.node}</span>;
        const t = first ? p.text.replace(strip, "") : p.text;
        first = false;
        return <span key={i}>{inline(t, `${n}-${i}`)}</span>;
      });
    };
    const end = isLast ? tail : null;
    if (line.length === 0) { blocks.push(<div key={n} className="md-gap">{end}</div>); return; }
    const heading = /^\s*(#{1,6})\s+/.exec(text);
    if (heading) { blocks.push(<div key={n} className="md-h">{render(/^\s*#{1,6}\s+/)}{end}</div>); return; }
    const bullet = /^(\s*)[-*•]\s+/.exec(text);
    if (bullet) {
      blocks.push(<div key={n} className="md-li" style={{ marginLeft: bullet[1].length * 8 }}>
        <span className="md-mark">•</span><span>{render(/^\s*[-*•]\s+/)}{end}</span></div>);
      return;
    }
    const numbered = /^(\s*)(\d+[.)])\s+/.exec(text);
    if (numbered) {
      blocks.push(<div key={n} className="md-li" style={{ marginLeft: numbered[1].length * 8 }}>
        <span className="md-mark">{numbered[2]}</span><span>{render(/^\s*\d+[.)]\s+/)}{end}</span></div>);
      return;
    }
    blocks.push(<div key={n} className="md-p">{render(/^$/)}{end}</div>);
  });
  return <>{blocks}</>;
}

import type { ReactNode } from "react";
import { useSearchParams } from "react-router";

import type { Keyword, KeywordChangeKind, SignalType } from "../api";
import { count, percent, signalName } from "../format";
import { MarkerGlyph } from "./TimelineChart";

export function SignalBadge({ type }: { type: SignalType }) {
  return (
    <span className={`badge badge-${type}`}>
      <svg width="10" height="10" viewBox="-6 -6 12 12" aria-hidden="true">
        <MarkerGlyph type={type} size={10} />
      </svg>
      {signalName(type)}
    </span>
  );
}

export function StatusBadge({ status }: { status: "active" | "retired" }) {
  return (
    <span className={`badge badge-${status}`}>{status === "active" ? "Active" : "Retired"}</span>
  );
}

/** The low-coverage flag of an interpretation: an icon and text, never colour alone. */
export function GroundingFlag({
  low,
  coverage,
}: {
  low: boolean | null;
  coverage?: number | null;
}) {
  if (low === null) return <span className="muted">-</span>;
  const text = coverage === undefined || coverage === null ? "" : ` ${percent(coverage)}`;
  return low ? (
    <span className="flag flag-warning">
      <span aria-hidden="true">!</span> Low coverage{text}
    </span>
  ) : (
    <span className="flag flag-ok">
      <span aria-hidden="true">✓</span> Grounded{text}
    </span>
  );
}

const CHANGE_NAMES: Record<KeywordChangeKind, string> = {
  entered: "Entered",
  left: "Left",
  rose: "Rose",
  fell: "Fell",
};
const CHANGE_ICONS: Record<KeywordChangeKind, string> = {
  entered: "+",
  left: "−",
  rose: "↑",
  fell: "↓",
};

export function ChangeBadge({ change }: { change: KeywordChangeKind }) {
  return (
    <span className={`change change-${change}`}>
      <span aria-hidden="true">{CHANGE_ICONS[change]}</span> {CHANGE_NAMES[change]}
    </span>
  );
}

export function Keywords({
  keywords,
  highlight,
}: {
  keywords: (Keyword | string)[];
  highlight?: Set<string>;
}) {
  if (keywords.length === 0) return <span className="muted">No keywords</span>;
  return (
    <ul className="chips" aria-label="Keywords">
      {keywords.map((keyword) => {
        const term = typeof keyword === "string" ? keyword : keyword.term;
        return (
          <li key={term} className={highlight?.has(term) ? "chip chip-new" : "chip"}>
            {term.replaceAll("_", " ")}
          </li>
        );
      })}
    </ul>
  );
}

export function PageHeader({
  title,
  eyebrow,
  children,
}: {
  title: ReactNode;
  eyebrow?: ReactNode;
  children?: ReactNode;
}) {
  return (
    <header className="page-header">
      {eyebrow && <p className="eyebrow">{eyebrow}</p>}
      <h1>{title}</h1>
      {children}
    </header>
  );
}

/** Previous and next buttons that move the `offset` search parameter. */
export function Pager({ total, limit, offset }: { total: number; limit: number; offset: number }) {
  const [params, setParams] = useSearchParams();
  if (total <= limit) return null;
  const move = (next: number) => {
    const updated = new URLSearchParams(params);
    if (next > 0) updated.set("offset", String(next));
    else updated.delete("offset");
    setParams(updated);
  };
  return (
    <nav className="pager" aria-label="Pages">
      <button
        type="button"
        className="button"
        disabled={offset === 0}
        onClick={() => move(Math.max(0, offset - limit))}
      >
        Previous
      </button>
      <span className="muted">
        {count(offset + 1)} to {count(Math.min(offset + limit, total))} of {count(total)}
      </span>
      <button
        type="button"
        className="button"
        disabled={offset + limit >= total}
        onClick={() => move(offset + limit)}
      >
        Next
      </button>
    </nav>
  );
}

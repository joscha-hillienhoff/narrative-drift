import { useEffect, useState, type ReactNode } from "react";
import { Link, useLocation, useNavigate, useSearchParams } from "react-router";

import type { Classification, Keyword, KeywordChangeKind, SignalType, TopicStatus } from "../api";
import { classificationName, count, percent, signalName, term } from "../format";

export function SignalBadge({ type }: { type: SignalType }) {
  return (
    <span className={`badge kind-${type}`}>
      <span className="dot" aria-hidden="true" />
      {signalName(type)}
    </span>
  );
}

/** The model's classification of a shift; nothing when there is none. */
export function ClassificationBadge({ value }: { value: Classification | null }) {
  if (value === null) return null;
  return <span className="badge badge-class">{classificationName(value)}</span>;
}

/** Marks a topic or shift that belongs to a user topic rather than to the topic model. */
export function UserTopicBadge() {
  return (
    <span className="badge badge-user">
      <span className="dot" aria-hidden="true" />
      Your topic
    </span>
  );
}

export function StatusBadge({ status }: { status: TopicStatus }) {
  return (
    <span className={`badge status-${status}`}>
      <span className="dot" aria-hidden="true" />
      {status === "active" ? "Active" : "Retired"}
    </span>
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

export function ChangeBadge({ change }: { change: KeywordChangeKind }) {
  return <span className={`badge change-${change}`}>{CHANGE_NAMES[change]}</span>;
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
        const value = typeof keyword === "string" ? keyword : keyword.term;
        return (
          <li key={value} className={highlight?.has(value) ? "chip chip-new" : "chip"}>
            {term(value)}
          </li>
        );
      })}
    </ul>
  );
}

/** The heading of a list view: eyebrow, title and description, with a count on the right. */
export function PageHeader({
  eyebrow,
  title,
  description,
  aside,
}: {
  eyebrow: string;
  title: ReactNode;
  description?: ReactNode;
  aside?: ReactNode;
}) {
  return (
    <header className="page-header">
      <div>
        <p className="eyebrow eyebrow-accent">{eyebrow}</p>
        <h1>{title}</h1>
        {description && <p className="lead">{description}</p>}
      </div>
      {aside && <p className="page-count">{aside}</p>}
    </header>
  );
}

/** The full-width band at the top of a detail view. */
export function Band({ children, narrow = false }: { children: ReactNode; narrow?: boolean }) {
  return (
    <div className="band">
      <div className={narrow ? "band-inner narrow" : "band-inner"}>{children}</div>
    </div>
  );
}

/** Back to the page this one was opened from, or to `fallback` when it was opened directly. */
export function BackButton({ fallback, label = "Back" }: { fallback: string; label?: string }) {
  const navigate = useNavigate();
  const location = useLocation();
  const fromApp = location.key !== "default";
  return (
    <button
      type="button"
      className="pill"
      onClick={() => (fromApp ? navigate(-1) : navigate(fallback))}
    >
      <span aria-hidden="true">←</span> {label}
    </button>
  );
}

export function Stat({
  label,
  value,
  detail,
  tone,
}: {
  label: string;
  value: ReactNode;
  detail?: ReactNode;
  tone?: "accent";
}) {
  return (
    <div className={tone ? `stat stat-${tone}` : "stat"}>
      <dt>{label}</dt>
      <dd>
        <span className="stat-value">{value}</span>
        {detail && <span className="stat-detail">{detail}</span>}
      </dd>
    </div>
  );
}

/** A section card with an eyebrow above its heading. */
export function Card({
  eyebrow,
  title,
  aside,
  children,
  className,
}: {
  eyebrow?: string;
  title?: string;
  aside?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  const id = title ? `card-${title.toLowerCase().replace(/[^a-z0-9]+/g, "-")}` : undefined;
  return (
    <section className={className ? `card ${className}` : "card"} aria-labelledby={id}>
      {(eyebrow || title || aside) && (
        <div className="card-head">
          <div>
            {eyebrow && <p className="eyebrow">{eyebrow}</p>}
            {title && <h2 id={id}>{title}</h2>}
          </div>
          {aside}
        </div>
      )}
      {children}
    </section>
  );
}

/** A circular marker in the colour of a shift type. */
export function Marker({ type }: { type: SignalType }) {
  return (
    <span className={`marker kind-${type}`} title={signalName(type)}>
      <span className="dot" />
    </span>
  );
}

/** A toggle pill; `pressed` marks the active choice. */
export function Pill({
  pressed,
  onClick,
  children,
  className,
}: {
  pressed: boolean;
  onClick: () => void;
  children: ReactNode;
  className?: string;
}) {
  return (
    <button
      type="button"
      className={className ? `pill ${className}` : "pill"}
      aria-pressed={pressed}
      onClick={onClick}
    >
      {children}
    </button>
  );
}

/** A search field that applies its text 250 ms after the last keystroke. */
export function SearchField({
  value,
  onChange,
  placeholder,
  label = "Search",
}: {
  value: string;
  onChange: (value: string) => void;
  placeholder: string;
  label?: string;
}) {
  const [text, setText] = useState(value);
  const [applied, setApplied] = useState(value);
  // A value set from outside, such as a reset, replaces the text.
  if (value !== applied) {
    setApplied(value);
    setText(value);
  }
  useEffect(() => {
    if (text.trim() === applied) return;
    const timer = setTimeout(() => {
      setApplied(text.trim());
      onChange(text.trim());
    }, 250);
    return () => clearTimeout(timer);
  }, [text, applied, onChange]);
  return (
    <label className="field">
      <span>{label}</span>
      <span className="search">
        <svg viewBox="0 0 20 20" width="16" height="16" aria-hidden="true">
          <circle cx="8.5" cy="8.5" r="5.5" fill="none" stroke="currentColor" strokeWidth="2" />
          <path d="m13 13 4 4" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
        </svg>
        <input
          type="search"
          value={text}
          placeholder={placeholder}
          onChange={(event) => setText(event.target.value)}
        />
      </span>
    </label>
  );
}

/** Page buttons over the `offset` search parameter: first, back, next and last, or numbers. */
export function Pagination({
  total,
  limit,
  offset,
  numbered = false,
}: {
  total: number;
  limit: number;
  offset: number;
  numbered?: boolean;
}) {
  const [params, setParams] = useSearchParams();
  const pages = Math.max(1, Math.ceil(total / limit));
  const page = Math.min(pages, Math.floor(offset / limit) + 1);
  if (pages <= 1) return null;
  const go = (target: number) => {
    const next = new URLSearchParams(params);
    if (target > 1) next.set("offset", String((target - 1) * limit));
    else next.delete("offset");
    setParams(next);
    window.scrollTo?.({ top: 0, behavior: "smooth" });
  };
  const button = (label: string, target: number, disabled: boolean, primary = false) => (
    <button
      key={label}
      type="button"
      className={primary ? "pill pill-primary" : "pill"}
      disabled={disabled}
      onClick={() => go(target)}
    >
      {label}
    </button>
  );
  return (
    <nav className="card pagination" aria-label="Pages">
      <span>
        Page <strong>{count(page)}</strong> of {count(pages)}
      </span>
      <div className="pagination-buttons">
        {numbered ? (
          <>
            {button("Previous", page - 1, page === 1)}
            {pageWindow(page, pages).map((item, index) =>
              item === null ? (
                <span key={`gap-${index}`} className="muted" aria-hidden="true">
                  …
                </span>
              ) : (
                <button
                  key={item}
                  type="button"
                  className="page-number"
                  aria-current={item === page ? "page" : undefined}
                  aria-label={`Page ${item}`}
                  onClick={() => go(item)}
                >
                  {item}
                </button>
              ),
            )}
            {button("Next", page + 1, page === pages)}
          </>
        ) : (
          <>
            {button("First", 1, page === 1)}
            {button("Back", page - 1, page === 1)}
            {button("Next", page + 1, page === pages, true)}
            {button("Last", pages, page === pages)}
          </>
        )}
      </div>
    </nav>
  );
}

/** Page numbers to show: all of up to seven, else the ends and a window around `page`. */
function pageWindow(page: number, pages: number): (number | null)[] {
  if (pages <= 7) return Array.from({ length: pages }, (_, i) => i + 1);
  if (page <= 4) return [1, 2, 3, 4, 5, null, pages];
  if (page >= pages - 3) return [1, null, pages - 4, pages - 3, pages - 2, pages - 1, pages];
  return [1, null, page - 1, page, page + 1, null, pages];
}

export function TopicLink({ to, children }: { to: string; children: ReactNode }) {
  return (
    <Link to={to} className="chip-link">
      <span className="dot" aria-hidden="true" />
      {children}
    </Link>
  );
}

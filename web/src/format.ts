// Display helpers. All dates are shown as UTC calendar days, like the API's date parameters.

import type { Classification, Keyword, SignalType } from "./api";

const DAY_MS = 86_400_000;

/** `YYYY-MM-DD` of an ISO datetime, in UTC. */
export function day(iso: string): string {
  return new Date(iso).toISOString().slice(0, 10);
}

const dateFormats = {
  long: new Intl.DateTimeFormat("en-GB", { dateStyle: "long", timeZone: "UTC" }),
  medium: new Intl.DateTimeFormat("en-GB", { dateStyle: "medium", timeZone: "UTC" }),
  short: new Intl.DateTimeFormat("en-GB", { day: "numeric", month: "short", timeZone: "UTC" }),
  time: new Intl.DateTimeFormat("en-GB", {
    dateStyle: "medium",
    timeStyle: "short",
    timeZone: "UTC",
  }),
};

/** An ISO datetime or day as a date, e.g. "12 March 2025" (long), "12 Mar 2025" or "12 Mar". */
export function date(iso: string, style: "long" | "medium" | "short" = "medium"): string {
  return dateFormats[style].format(new Date(iso));
}

/** An ISO datetime as date and time in UTC. */
export function dateTime(iso: string): string {
  return `${dateFormats.time.format(new Date(iso))} UTC`;
}

/** The day `days` after a `YYYY-MM-DD` day (or before, if negative). */
export function addDays(dayValue: string, days: number): string {
  return new Date(new Date(`${dayValue}T00:00:00Z`).getTime() + days * DAY_MS)
    .toISOString()
    .slice(0, 10);
}

/** The day `months` before a `YYYY-MM-DD` day. */
export function monthsBefore(dayValue: string, months: number): string {
  const value = new Date(`${dayValue}T00:00:00Z`);
  value.setUTCMonth(value.getUTCMonth() - months);
  return value.toISOString().slice(0, 10);
}

/** The Monday of the ISO week of a `YYYY-MM-DD` day. */
export function mondayOf(dayValue: string): string {
  const weekday = new Date(`${dayValue}T00:00:00Z`).getUTCDay();
  return addDays(dayValue, -((weekday + 6) % 7));
}

/** The ISO week of a day as an `<input type="week">` value, e.g. "2025-W03". */
export function weekValue(dayValue: string): string {
  const thursday = new Date(`${addDays(mondayOf(dayValue), 3)}T00:00:00Z`);
  const year = thursday.getUTCFullYear();
  const week = Math.floor((thursday.getTime() - Date.UTC(year, 0, 1)) / DAY_MS / 7) + 1;
  return `${year}-W${String(week).padStart(2, "0")}`;
}

/** The Monday of an ISO week given as "YYYY-Www", or null. */
export function weekStart(value: string): string | null {
  const match = /^(\d{4})-W(\d{2})$/.exec(value);
  if (!match) return null;
  const jan4 = `${match[1]}-01-04`;
  return addDays(mondayOf(jan4), (Number(match[2]) - 1) * 7);
}

/** Whole days from one `YYYY-MM-DD` day to another, both counted. */
export function daySpan(first: string, last: string): number {
  const diff = new Date(`${last}T00:00:00Z`).getTime() - new Date(`${first}T00:00:00Z`).getTime();
  return Math.round(diff / DAY_MS) + 1;
}

const integer = new Intl.NumberFormat("en-US");
const compactFormat = new Intl.NumberFormat("en-US", {
  notation: "compact",
  maximumFractionDigits: 1,
});

/** A number in compact notation, e.g. "1.2M". */
export function compact(value: number): string {
  return compactFormat.format(value);
}

export function count(value: number): string {
  return integer.format(value);
}

export function decimal(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined) return "-";
  return value.toFixed(digits);
}

export function percent(value: number | null | undefined): string {
  if (value === null || value === undefined) return "-";
  return `${Math.round(value * 100)}%`;
}

/** US dollars, with two significant digits for the fractions of a cent a single call costs. */
export function usd(value: number | null | undefined): string {
  if (value === null || value === undefined) return "unpriced";
  if (value === 0) return "$0.00";
  if (value < 0.01) return `$${value.toPrecision(2)}`;
  return `$${value.toFixed(2)}`;
}

export function topicName(topicId: number, label: string | null | undefined): string {
  return label ?? `Topic ${topicId}`;
}

/** A keyword as shown: multi-word terms are stored with underscores. */
export function term(value: string): string {
  return value.replaceAll("_", " ");
}

/** Text cut at a word boundary near `length` characters, with an ellipsis. */
export function excerpt(text: string, length = 220): string {
  const flat = text.replace(/\s+/g, " ").trim();
  if (flat.length <= length) return flat;
  const cut = flat.slice(0, length);
  return `${cut.slice(0, Math.max(cut.lastIndexOf(" "), length * 0.6)).trimEnd()}…`;
}

/** The label of a topic or, while it has none, its three best keywords. */
export function topicTitle(topicId: number, label: string | null, keywords: Keyword[]): string {
  if (label !== null) return label;
  if (keywords.length === 0) return `Topic ${topicId}`;
  return keywords
    .slice(0, 3)
    .map((k) => k.term.replaceAll("_", " "))
    .join(", ");
}

const SIGNAL_NAMES: Record<SignalType, string> = {
  birth: "Birth",
  death: "Death",
  volume: "Volume",
  drift: "Drift",
};

export function signalName(type: SignalType): string {
  return SIGNAL_NAMES[type];
}

const CLASSIFICATION_NAMES: Record<Classification, string> = {
  content_shift: "Content shift",
  narrative_shift: "Narrative shift",
  volume_change: "Volume change",
};

export function classificationName(value: Classification | null): string {
  return value === null ? "-" : CLASSIFICATION_NAMES[value];
}

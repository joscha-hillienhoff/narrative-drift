// Display helpers. All dates are shown as UTC calendar days, like the API's date parameters.

import type { Classification, Keyword, SignalType } from "./api";

const DAY_MS = 86_400_000;

/** `YYYY-MM-DD` of an ISO datetime, in UTC. */
export function day(iso: string): string {
  return new Date(iso).toISOString().slice(0, 10);
}

/** A period `[start, end)` as its first and last day. */
export function period(start: string, end: string): string {
  const first = day(start);
  const last = new Date(new Date(end).getTime() - DAY_MS).toISOString().slice(0, 10);
  return first === last ? first : `${first} to ${last}`;
}

const integer = new Intl.NumberFormat("en-US");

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

// Date range presets for the range bars, relative to the last day of the data.

import { addDays, monthsBefore } from "./format";

export interface Range {
  since: string | null;
  until: string | null;
}

export interface Preset {
  label: string;
  /** The first day of the preset's range, given the last day of the data; null for all of it. */
  since: (last: string) => string | null;
}

const months = (label: string, n: number): Preset => ({
  label,
  since: (last) => monthsBefore(last, n),
});

export const HISTORY_PRESETS: Preset[] = [
  { label: "Full history", since: () => null },
  months("5 years", 60),
  months("2 years", 24),
  months("1 year", 12),
  months("6 months", 6),
];

export const PERIOD_PRESETS: Preset[] = [
  { label: "Week", since: (last) => addDays(last, -6) },
  months("Month", 1),
  months("Quarter", 3),
  months("Year", 12),
];

/** The range a preset selects, clamped to the data from `first` to `last`. */
export function presetRange(preset: Preset, first: string, last: string): Range {
  const since = preset.since(last);
  if (since === null) return { since: null, until: null };
  return { since: since < first ? first : since, until: last };
}

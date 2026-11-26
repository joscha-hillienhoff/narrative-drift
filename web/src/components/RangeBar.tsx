import { presetRange, type Preset, type Range } from "../ranges";
import { Pill } from "./Bits";

/**
 * Range presets and From/To fields. A preset is shown as chosen while the range is exactly
 * its own; editing a field makes the range custom.
 */
export function RangeBar({
  presets,
  first,
  last,
  value,
  onChange,
  custom = false,
  className = "range-bar",
}: {
  presets: Preset[];
  first: string;
  last: string;
  value: Range;
  onChange: (range: Range) => void;
  /** Offer a "Custom range" choice, chosen while no preset matches. */
  custom?: boolean;
  className?: string;
}) {
  // Short data can clamp several presets to the same range; the widest of them is shown.
  const matching = presets
    .filter((preset) => {
      const range = presetRange(preset, first, last);
      return range.since === value.since && range.until === value.until;
    })
    .sort((a, b) => (a.since(last) ?? "").localeCompare(b.since(last) ?? ""))[0];
  const shownSince = value.since ?? first;
  const shownUntil = value.until ?? last;
  return (
    <div className={className}>
      <div className="pills" role="group" aria-label="Range presets">
        {presets.map((preset) => (
          <Pill
            key={preset.label}
            pressed={preset === matching}
            className="pill-accent"
            onClick={() => onChange(presetRange(preset, first, last))}
          >
            {preset.label}
          </Pill>
        ))}
        {custom && (
          <Pill
            pressed={matching === undefined}
            className="pill-accent"
            onClick={() => onChange({ since: shownSince, until: shownUntil })}
          >
            Custom range
          </Pill>
        )}
      </div>
      <div className="range-fields">
        <label className="field">
          <span>From</span>
          <input
            type="date"
            value={shownSince}
            min={first}
            max={shownUntil}
            onChange={(event) =>
              event.target.value && onChange({ since: event.target.value, until: shownUntil })
            }
          />
        </label>
        <label className="field">
          <span>To</span>
          <input
            type="date"
            value={shownUntil}
            min={shownSince}
            max={last}
            onChange={(event) =>
              event.target.value && onChange({ since: shownSince, until: event.target.value })
            }
          />
        </label>
      </div>
    </div>
  );
}

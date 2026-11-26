import { useEffect, useRef, useState, type PointerEvent, type ReactNode } from "react";

import { SIGNAL_TYPES, type SignalCounts, type SignalType } from "../api";
import { count, date, signalName } from "../format";

function useWidth<T extends HTMLElement>(fallback: number) {
  const ref = useRef<T>(null);
  const [width, setWidth] = useState(fallback);
  useEffect(() => {
    const element = ref.current;
    if (!element || typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(([entry]) => {
      if (entry) setWidth(Math.max(240, Math.floor(entry.contentRect.width)));
    });
    observer.observe(element);
    return () => observer.disconnect();
  }, []);
  return [ref, width] as const;
}

/**
 * A smooth curve through every point that never overshoots them (monotone cubic interpolation,
 * after Fritsch and Carlson), so counts never dip below zero between periods.
 */
function smoothPath(points: [number, number][]): string {
  const xy = (p: [number, number]) => `${p[0].toFixed(1)},${p[1].toFixed(1)}`;
  if (points.length < 3) return points.map((p, i) => `${i === 0 ? "M" : "L"}${xy(p)}`).join("");
  const n = points.length;
  const slopes = points
    .slice(1)
    .map((p, i) => (p[1] - points[i]![1]) / (p[0] - points[i]![0] || 1));
  const tangents = points.map((_, i) => {
    if (i === 0) return slopes[0]!;
    if (i === n - 1) return slopes[n - 2]!;
    const before = slopes[i - 1]!;
    const after = slopes[i]!;
    return before * after <= 0 ? 0 : (2 * before * after) / (before + after);
  });
  let path = `M${xy(points[0]!)}`;
  for (let i = 0; i < n - 1; i += 1) {
    const [x0, y0] = points[i]!;
    const [x1, y1] = points[i + 1]!;
    const third = (x1 - x0) / 3;
    path += `C${xy([x0 + third, y0 + tangents[i]! * third])} ${xy([x1 - third, y1 - tangents[i + 1]! * third])} ${xy([x1, y1])}`;
  }
  return path;
}

/** The top of a y axis: four equal steps of 1, 2, 2.5 or 5 times a power of ten. */
function niceMax(value: number): number {
  if (value <= 4) return 4;
  const magnitude = 10 ** Math.floor(Math.log10(value / 4));
  const step = [1, 2, 2.5, 5, 10].find((s) => s * magnitude * 4 >= value) ?? 10;
  return step * magnitude * 4;
}

export interface TrendSeries {
  name: string;
  /** A CSS colour, usually a variable. */
  color: string;
  values: (number | null)[];
}

export interface TrendMarker {
  index: number;
  type: SignalType;
  label: string;
}

const MARGIN = { top: 14, right: 12, bottom: 26, left: 44 };

/**
 * One or two series over evenly spaced periods as smooth lines, optionally with an area under
 * the first and shift markers as dashed verticals. The y axis runs from 0 to 1 (`unit`) or to a
 * round number above the largest value. Hovering shows every value at the nearest period.
 */
export function TrendChart({
  periods,
  series,
  domain = "auto",
  format = (value) => count(value),
  markers = [],
  area = false,
  height = 240,
  label,
}: {
  /** One ISO date per period, oldest first. */
  periods: string[];
  series: TrendSeries[];
  domain?: "unit" | "auto";
  format?: (value: number) => string;
  markers?: TrendMarker[];
  area?: boolean;
  height?: number;
  label: string;
}) {
  const [ref, width] = useWidth<HTMLDivElement>(560);
  const [hover, setHover] = useState<number | null>(null);
  const n = periods.length;
  const plotWidth = width - MARGIN.left - MARGIN.right;
  const plotHeight = height - MARGIN.top - MARGIN.bottom;
  const largest = Math.max(0, ...series.flatMap((s) => s.values.filter((v) => v !== null)));
  const yMax = domain === "unit" ? 1 : niceMax(largest);
  const x = (i: number) => MARGIN.left + (n <= 1 ? plotWidth / 2 : (i / (n - 1)) * plotWidth);
  const y = (v: number) => MARGIN.top + plotHeight - (Math.min(v, yMax) / yMax) * plotHeight;
  const ticks = [0, 1, 2, 3, 4].map((i) => (yMax / 4) * i);
  const xTicks = n <= 1 ? [0] : [...new Set([0, Math.floor((n - 1) / 2), n - 1])];
  const active = hover === null ? null : Math.min(hover, n - 1);

  const onPointerMove = (event: PointerEvent<SVGSVGElement>) => {
    const left = event.currentTarget.getBoundingClientRect().left;
    const ratio = (event.clientX - left - MARGIN.left) / Math.max(1, plotWidth);
    setHover(Math.max(0, Math.min(n - 1, Math.round(ratio * (n - 1)))));
  };
  const flip = active !== null && x(active) > width * 0.6;

  return (
    <div ref={ref} className="chart">
      <svg
        width={width}
        height={height}
        role="img"
        aria-label={label}
        onPointerMove={onPointerMove}
        onPointerLeave={() => setHover(null)}
      >
        {ticks.map((tick) => (
          <g key={tick}>
            <line
              className={tick === 0 ? "axis" : "grid"}
              x1={MARGIN.left}
              x2={width - MARGIN.right}
              y1={y(tick)}
              y2={y(tick)}
            />
            <text className="tick" x={MARGIN.left - 8} y={y(tick)} dy="0.32em" textAnchor="end">
              {format(tick)}
            </text>
          </g>
        ))}
        {xTicks.map((i) => (
          <text
            key={i}
            className="tick"
            x={x(i)}
            y={height - 6}
            textAnchor={n > 1 && i === 0 ? "start" : n > 1 && i === n - 1 ? "end" : "middle"}
          >
            {periods[i] ? date(periods[i], "medium") : ""}
          </text>
        ))}
        {markers.map((marker, i) => (
          <line
            key={`${marker.index}-${marker.type}-${i}`}
            className={`shift-line kind-${marker.type}`}
            x1={x(marker.index)}
            x2={x(marker.index)}
            y1={MARGIN.top}
            y2={MARGIN.top + plotHeight}
          />
        ))}
        {series.map((s, index) => {
          const points = s.values.flatMap((v, i) =>
            v === null ? [] : [[x(i), y(v)] as [number, number]],
          );
          if (points.length === 0) return null;
          return (
            <g key={s.name} style={{ color: s.color }}>
              {area && index === 0 && points.length > 1 && (
                <path
                  className="area"
                  d={`${smoothPath(points)}L${points.at(-1)![0].toFixed(1)},${y(0)}L${points[0]![0].toFixed(1)},${y(0)}Z`}
                />
              )}
              {points.length > 1 ? (
                <path className="line" d={smoothPath(points)} />
              ) : (
                <circle className="dot" cx={points[0]![0]} cy={points[0]![1]} r={4} />
              )}
            </g>
          );
        })}
        {active !== null && (
          <>
            <line
              className="crosshair"
              x1={x(active)}
              x2={x(active)}
              y1={MARGIN.top}
              y2={MARGIN.top + plotHeight}
            />
            {series.map((s) => {
              const value = s.values[active];
              if (value === null || value === undefined) return null;
              return (
                <circle
                  key={s.name}
                  className="dot"
                  style={{ color: s.color }}
                  cx={x(active)}
                  cy={y(value)}
                  r={4}
                />
              );
            })}
          </>
        )}
      </svg>
      {active !== null && (
        <div
          className="tooltip"
          aria-hidden="true"
          style={
            flip
              ? { right: width - x(active) + 12, top: MARGIN.top }
              : { left: x(active) + 12, top: MARGIN.top }
          }
        >
          <p className="tooltip-title">{date(periods[active]!, "medium")}</p>
          <ul>
            {series.map((s) => {
              const value = s.values[active];
              return (
                <li key={s.name}>
                  <span className="key" style={{ background: s.color }} />
                  <span className="tooltip-name">{s.name}</span>
                  <strong>{value === null || value === undefined ? "-" : format(value)}</strong>
                </li>
              );
            })}
          </ul>
          {markers.some((m) => m.index === active) && (
            <ul className="tooltip-shifts">
              {markers
                .filter((m) => m.index === active)
                .map((m, i) => (
                  <li key={i}>{m.label}</li>
                ))}
            </ul>
          )}
        </div>
      )}
    </div>
  );
}

/** A legend of coloured keys, below a chart. */
export function Legend({
  items,
}: {
  items: { name: string; color?: string; type?: SignalType }[];
}) {
  return (
    <ul className="legend" aria-label="Legend">
      {items.map((item) => (
        <li key={item.name}>
          <span
            className={item.type ? `key-dot kind-${item.type}` : "key-dot"}
            style={item.color ? { background: item.color } : undefined}
          />
          {item.name}
        </li>
      ))}
    </ul>
  );
}

export function KindLegend() {
  return <Legend items={SIGNAL_TYPES.map((type) => ({ name: signalName(type), type }))} />;
}

/** The narrowest slot a period gets before the bars scroll instead of shrinking. */
const MIN_SLOT = 7;

/** Shift onsets per period as stacked bars, one slot per period; it scrolls when too wide. */
export function StackedBars({
  periods,
  label,
}: {
  periods: { start: string; counts: SignalCounts }[];
  label: string;
}) {
  const [ref, available] = useWidth<HTMLDivElement>(560);
  const [hover, setHover] = useState<number | null>(null);
  const height = 200;
  const top = 10;
  const bottom = 24;
  const left = 34;
  const right = 16;
  const slot = Math.min(28, Math.max(MIN_SLOT, (available - left - right) / periods.length));
  const barWidth = Math.max(4, slot * 0.65);
  const width = left + periods.length * slot + right;
  const plot = height - top - bottom;
  const totals = periods.map((p) => SIGNAL_TYPES.reduce((sum, type) => sum + p.counts[type], 0));
  const max = Math.max(1, ...totals);
  const y = (value: number) => top + plot - (value / max) * plot;
  const ticks = [...new Set([0, Math.round(max / 2), max])];
  const order: SignalType[] = ["birth", "death", "drift", "volume"];
  const active = hover === null ? null : periods[hover];
  const tooltipLeft = hover === null ? 0 : left + hover * slot + slot;
  const flip = tooltipLeft > width - 180;

  return (
    <div className="chart bars-scroll" ref={ref}>
      <svg width={width} height={height} role="img" aria-label={label}>
        {ticks.map((tick) => (
          <g key={tick}>
            <line
              className={tick === 0 ? "axis" : "grid"}
              x1={left}
              x2={width - 8}
              y1={y(tick)}
              y2={y(tick)}
            />
            <text className="tick" x={left - 6} y={y(tick)} dy="0.32em" textAnchor="end">
              {count(tick)}
            </text>
          </g>
        ))}
        {periods.map((period, i) => {
          let base = 0;
          const slotX = left + i * slot;
          return (
            <g
              key={period.start}
              onPointerEnter={() => setHover(i)}
              onPointerLeave={() => setHover(null)}
            >
              <rect
                className={hover === i ? "slot slot-active" : "slot"}
                x={slotX}
                y={top}
                width={slot}
                height={plot}
              />
              {order.map((type) => {
                const value = period.counts[type];
                if (value === 0) return null;
                const y0 = y(base);
                base += value;
                const h = Math.max(1.5, y0 - y(base));
                return (
                  <rect
                    key={type}
                    className={`segment kind-${type}`}
                    x={slotX + (slot - barWidth) / 2}
                    y={y0 - h}
                    width={barWidth}
                    height={h}
                  />
                );
              })}
            </g>
          );
        })}
        {periods.length > 0 && (
          <>
            <text className="tick" x={left} y={height - 6}>
              {date(periods[0]!.start, "medium")}
            </text>
            {periods.length > 1 && (
              <text
                className="tick"
                x={left + periods.length * slot}
                y={height - 6}
                textAnchor="end"
              >
                {date(periods.at(-1)!.start, "medium")}
              </text>
            )}
          </>
        )}
      </svg>
      {active && hover !== null && (
        <div
          className="tooltip"
          aria-hidden="true"
          style={
            flip ? { right: width - tooltipLeft + slot + 8, top } : { left: tooltipLeft + 4, top }
          }
        >
          <p className="tooltip-title">
            {date(active.start, "medium")} · {count(totals[hover] ?? 0)} total
          </p>
          <ul>
            {SIGNAL_TYPES.filter((type) => active.counts[type] > 0).map((type) => (
              <li key={type}>
                <span className={`key-dot kind-${type}`} />
                <span className="tooltip-name">{signalName(type)}</span>
                <strong>{count(active.counts[type])}</strong>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}

/** Horizontal bars, one row per item, scaled to the largest value. */
export function BarList({
  items,
  label,
}: {
  items: {
    key: string | number;
    name: ReactNode;
    value: number;
    title?: string;
    onSelect?: () => void;
  }[];
  label: string;
}) {
  const max = Math.max(1, ...items.map((item) => item.value));
  return (
    <ul className="bar-list" aria-label={label}>
      {items.map((item) => {
        const body = (
          <>
            <span className="bar-head">
              <span className="bar-name" title={item.title}>
                {item.name}
              </span>
              <strong>{count(item.value)}</strong>
            </span>
            <span className="bar-track">
              <span className="bar-fill" style={{ width: `${(item.value / max) * 100}%` }} />
            </span>
          </>
        );
        return (
          <li key={item.key}>
            {item.onSelect ? (
              <button type="button" className="bar-row" onClick={item.onSelect}>
                {body}
              </button>
            ) : (
              <div className="bar-row">{body}</div>
            )}
          </li>
        );
      })}
    </ul>
  );
}

/** Vertical bars of counts per day, with the day under each. */
export function ColumnBars({
  items,
  label,
}: {
  items: { day: string; value: number }[];
  label: string;
}) {
  const max = Math.max(1, ...items.map((item) => item.value));
  return (
    <ol className="columns" aria-label={label}>
      {items.map((item) => (
        <li key={item.day} title={`${date(item.day, "medium")}: ${count(item.value)}`}>
          <span className="column-track">
            <span
              className="column-fill"
              style={{ height: `${Math.max(4, (item.value / max) * 100)}%` }}
            >
              <span className="column-value">
                {count(item.value)}
                <span className="visually-hidden"> articles</span>
              </span>
            </span>
          </span>
          <span className="column-label">{date(item.day, "short")}</span>
        </li>
      ))}
    </ol>
  );
}

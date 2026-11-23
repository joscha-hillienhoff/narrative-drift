import { useEffect, useRef, useState, type KeyboardEvent, type PointerEvent } from "react";
import { Link } from "react-router";

import type { SignalType } from "../api";
import { count, signalName } from "../format";

export interface Series {
  id: number;
  name: string;
  /** Categorical colour slot, 1 to 8; it follows the topic, not its rank. */
  slot: number;
  values: number[];
}

export interface Marker {
  id: number;
  seriesId: number;
  /** Index of the onset checkpoint. */
  index: number;
  type: SignalType;
  href: string;
}

const MARGIN = { top: 14, right: 16, bottom: 28, left: 44 };
const HEIGHT = 300;

/** The shape of a shift type, centred on the origin. */
export function MarkerGlyph({ type, size = 11 }: { type: SignalType; size?: number }) {
  const r = size / 2;
  switch (type) {
    case "birth":
      return <path d={`M0 ${-r} L${r} ${r * 0.8} L${-r} ${r * 0.8} Z`} />;
    case "death":
      return <path d={`M0 ${r} L${r} ${-r * 0.8} L${-r} ${-r * 0.8} Z`} />;
    case "volume":
      return <path d={`M0 ${-r} L${r} 0 L0 ${r} L${-r} 0 Z`} />;
    case "drift":
      return <circle r={r * 0.85} />;
  }
}

/** The top of the y axis: four equal steps of 1, 2, 2.5 or 5 times a power of ten. */
function niceMax(value: number): number {
  if (value <= 4) return 4;
  const magnitude = 10 ** Math.floor(Math.log10(value / 4));
  const step = [1, 2, 2.5, 5, 10].find((s) => s * magnitude * 4 >= value) ?? 10;
  return step * magnitude * 4;
}

function useWidth<T extends HTMLElement>(fallback: number) {
  const ref = useRef<T>(null);
  const [width, setWidth] = useState(fallback);
  useEffect(() => {
    const element = ref.current;
    if (!element || typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(([entry]) => {
      if (entry) setWidth(Math.max(280, Math.floor(entry.contentRect.width)));
    });
    observer.observe(element);
    return () => observer.disconnect();
  }, []);
  return [ref, width] as const;
}

/**
 * Article counts of a few topics per checkpoint as lines, with shift markers at their onsets.
 * A crosshair follows the pointer (or the arrow keys) and lists every series at that checkpoint.
 */
export function TimelineChart({
  labels,
  series,
  markers,
  dimmed = false,
  title,
}: {
  /** One label per checkpoint, oldest first. */
  labels: string[];
  series: Series[];
  markers: Marker[];
  dimmed?: boolean;
  title: string;
}) {
  const [containerRef, width] = useWidth<HTMLDivElement>(720);
  const [hover, setHover] = useState<number | null>(null);
  const plotWidth = width - MARGIN.left - MARGIN.right;
  const plotHeight = HEIGHT - MARGIN.top - MARGIN.bottom;
  const n = labels.length;
  const yMax = niceMax(Math.max(0, ...series.flatMap((s) => s.values)));
  const x = (index: number) =>
    MARGIN.left + (n <= 1 ? plotWidth / 2 : (index / (n - 1)) * plotWidth);
  const y = (value: number) => MARGIN.top + plotHeight - (value / yMax) * plotHeight;
  const yTicks = [0, 1, 2, 3, 4].map((i) => (yMax / 4) * i);
  const xTickCount = Math.max(2, Math.min(n, Math.floor(plotWidth / 110)));
  const xTicks =
    n <= 1
      ? [0]
      : Array.from(
          new Set(
            Array.from({ length: xTickCount }, (_, i) =>
              Math.round((i * (n - 1)) / (xTickCount - 1)),
            ),
          ),
        );
  const seriesById = new Map(series.map((s) => [s.id, s]));
  const stacked = new Map<string, number>();
  const active = hover === null ? null : Math.min(hover, n - 1);

  const indexAt = (clientX: number, element: SVGSVGElement) => {
    const left = element.getBoundingClientRect().left;
    const ratio = (clientX - left - MARGIN.left) / Math.max(1, plotWidth);
    return Math.max(0, Math.min(n - 1, Math.round(ratio * (n - 1))));
  };
  const onPointerMove = (event: PointerEvent<SVGSVGElement>) =>
    setHover(indexAt(event.clientX, event.currentTarget));
  const onKeyDown = (event: KeyboardEvent<SVGSVGElement>) => {
    if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
    event.preventDefault();
    const step = event.key === "ArrowLeft" ? -1 : 1;
    setHover((current) => Math.max(0, Math.min(n - 1, (current ?? (step > 0 ? -1 : n)) + step)));
  };

  const activeMarkers = active === null ? [] : markers.filter((m) => m.index === active);
  const tooltipLeft = active === null ? 0 : x(active);
  const flip = tooltipLeft > width * 0.6;

  return (
    <div ref={containerRef} className={dimmed ? "chart chart-dimmed" : "chart"}>
      <svg
        width={width}
        height={HEIGHT}
        role="img"
        aria-label={title}
        tabIndex={0}
        onPointerMove={onPointerMove}
        onPointerLeave={() => setHover(null)}
        onBlur={() => setHover(null)}
        onKeyDown={onKeyDown}
      >
        {yTicks.map((tick) => (
          <g key={tick}>
            <line
              className={tick === 0 ? "axis" : "grid"}
              x1={MARGIN.left}
              x2={width - MARGIN.right}
              y1={y(tick)}
              y2={y(tick)}
            />
            <text className="tick" x={MARGIN.left - 8} y={y(tick)} dy="0.32em" textAnchor="end">
              {count(tick)}
            </text>
          </g>
        ))}
        {xTicks.map((index) => (
          <text
            key={index}
            className="tick"
            x={x(index)}
            y={HEIGHT - 8}
            textAnchor={
              n > 1 && index === 0 ? "start" : n > 1 && index === n - 1 ? "end" : "middle"
            }
          >
            {labels[index]}
          </text>
        ))}
        {active !== null && (
          <line
            className="crosshair"
            x1={x(active)}
            x2={x(active)}
            y1={MARGIN.top}
            y2={MARGIN.top + plotHeight}
          />
        )}
        {series.map((s) => (
          <g key={s.id} style={{ color: `var(--series-${s.slot})` }}>
            {n > 1 ? (
              <path
                className="line"
                d={s.values
                  .map(
                    (value, i) => `${i === 0 ? "M" : "L"}${x(i).toFixed(1)},${y(value).toFixed(1)}`,
                  )
                  .join("")}
              />
            ) : (
              <circle className="dot" cx={x(0)} cy={y(s.values[0] ?? 0)} r={4} />
            )}
            {active !== null && (
              <circle className="dot" cx={x(active)} cy={y(s.values[active] ?? 0)} r={4} />
            )}
          </g>
        ))}
        {markers.map((marker) => {
          const s = seriesById.get(marker.seriesId);
          if (!s) return null;
          const value = s.values[marker.index] ?? 0;
          // Several shifts of one topic in one period stack upwards instead of hiding each other.
          const place = `${marker.seriesId} ${marker.index}`;
          const stack = stacked.get(place) ?? 0;
          stacked.set(place, stack + 1);
          return (
            <Link
              key={marker.id}
              to={marker.href}
              className="marker"
              aria-label={`${signalName(marker.type)} of ${s.name} at ${labels[marker.index]}`}
              style={{ color: `var(--series-${s.slot})` }}
            >
              <g
                transform={`translate(${x(marker.index).toFixed(1)},${(y(value) - stack * 14).toFixed(1)})`}
              >
                <circle className="hit" r={12} />
                <MarkerGlyph type={marker.type} />
              </g>
            </Link>
          );
        })}
      </svg>
      {active !== null && (
        <div
          className="tooltip"
          style={
            flip
              ? { right: width - tooltipLeft + 12, top: MARGIN.top }
              : { left: tooltipLeft + 12, top: MARGIN.top }
          }
          aria-hidden="true"
        >
          <p className="tooltip-title">{labels[active]}</p>
          <ul>
            {[...series]
              .sort((a, b) => (b.values[active] ?? 0) - (a.values[active] ?? 0))
              .map((s) => (
                <li key={s.id}>
                  <span className="key" style={{ background: `var(--series-${s.slot})` }} />
                  <strong>{count(s.values[active] ?? 0)}</strong>
                  <span className="tooltip-name">{s.name}</span>
                </li>
              ))}
          </ul>
          {activeMarkers.length > 0 && (
            <ul className="tooltip-shifts">
              {activeMarkers.map((m) => (
                <li key={m.id}>
                  {signalName(m.type)}: {seriesById.get(m.seriesId)?.name}
                </li>
              ))}
            </ul>
          )}
        </div>
      )}
    </div>
  );
}

export function ChartLegend({ series }: { series: Series[] }) {
  return (
    <div className="legend">
      <ul aria-label="Topics">
        {series.map((s) => (
          <li key={s.id}>
            <span className="key" style={{ background: `var(--series-${s.slot})` }} />
            {s.name}
          </li>
        ))}
      </ul>
      <ul aria-label="Shift markers" className="legend-markers">
        {(["birth", "death", "volume", "drift"] as const).map((type) => (
          <li key={type}>
            <svg width="12" height="12" viewBox="-6 -6 12 12" aria-hidden="true">
              <MarkerGlyph type={type} size={10} />
            </svg>
            {signalName(type)}
          </li>
        ))}
      </ul>
    </div>
  );
}

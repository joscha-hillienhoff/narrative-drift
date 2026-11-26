import { Link } from "react-router";

import type { ShiftSummary } from "../api";
import { date, topicName } from "../format";
import { href } from "../routes";
import { ClassificationBadge, Marker, SignalBadge } from "./Bits";

export const NO_INTERPRETATION = "No interpretation for this shift yet.";

/**
 * Shifts as cards: date, topic, type and classification, and the interpretation. With `rail`,
 * a vertical line links a marker per card on wide screens.
 */
export function ShiftCards({
  shifts,
  rail = true,
  showTopic = true,
  highlight = null,
  label,
}: {
  shifts: ShiftSummary[];
  rail?: boolean;
  showTopic?: boolean;
  highlight?: number | null;
  label: string;
}) {
  return (
    <ol className={rail ? "shift-cards rail" : "shift-cards"} aria-label={label}>
      {shifts.map((shift) => (
        <li key={shift.id} id={`shift-${shift.id}`} className="shift-row">
          {rail && <Marker type={shift.signal_type} />}
          <Link
            to={href.shift(shift.run, shift.id)}
            className={highlight === shift.id ? "shift-card highlighted" : "shift-card"}
          >
            <span className="shift-card-head">
              <span>
                <span className="shift-date">{date(shift.period_start, "long")}</span>
                {showTopic && (
                  <span className="shift-topic">
                    {topicName(shift.topic_id, shift.topic_label)}
                  </span>
                )}
              </span>
              <span className="badges">
                <SignalBadge type={shift.signal_type} />
                <ClassificationBadge value={shift.classification} />
              </span>
            </span>
            <span className="shift-summary">{shift.summary ?? NO_INTERPRETATION}</span>
          </Link>
        </li>
      ))}
    </ol>
  );
}

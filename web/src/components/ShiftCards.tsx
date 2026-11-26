import { Link } from "react-router";

import { isUserShift, type AnyShift } from "../api";
import { date, decimal } from "../format";
import { shiftHref, shiftKey, shiftTopic } from "../shifts";
import { ClassificationBadge, Marker, SignalBadge, UserTopicBadge } from "./Bits";

export const NO_INTERPRETATION = "No interpretation for this shift yet.";

/**
 * Shifts as cards: date, topic, type and classification, and the interpretation. With `rail`,
 * a vertical line links a marker per card on wide screens. Shifts of user topics are marked.
 */
export function ShiftCards({
  shifts,
  rail = true,
  showTopic = true,
  highlight = null,
  label,
}: {
  shifts: AnyShift[];
  rail?: boolean;
  showTopic?: boolean;
  highlight?: string | null;
  label: string;
}) {
  return (
    <ol className={rail ? "shift-cards rail" : "shift-cards"} aria-label={label}>
      {shifts.map((shift) => {
        const key = shiftKey(shift);
        const user = isUserShift(shift);
        return (
          <li key={key} id={key} className="shift-row">
            {rail && <Marker type={shift.signal_type} />}
            <Link
              to={shiftHref(shift)}
              className={highlight === key ? "shift-card highlighted" : "shift-card"}
            >
              <span className="shift-card-head">
                <span>
                  <span className="shift-date">{date(shift.period_start, "long")}</span>
                  {showTopic && <span className="shift-topic">{shiftTopic(shift)}</span>}
                </span>
                <span className="badges">
                  {user && showTopic && <UserTopicBadge />}
                  <SignalBadge type={shift.signal_type} />
                  <ClassificationBadge value={shift.classification} />
                </span>
              </span>
              <span className="shift-summary">
                {shift.summary ??
                  (user
                    ? `Score ${decimal(shift.score)}. Not interpreted yet: open it for the keyword changes and the articles behind it.`
                    : NO_INTERPRETATION)}
              </span>
            </Link>
          </li>
        );
      })}
    </ol>
  );
}

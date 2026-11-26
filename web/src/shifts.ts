// Helpers for showing shifts of detected topics and of user topics alike.

import { isUserShift, type AnyShift, type ShiftDetail } from "./api";
import { count, date, decimal, topicName } from "./format";
import { href } from "./routes";

/** A key that is unique across the shifts of detected topics and of user topics. */
export function shiftKey(shift: AnyShift): string {
  return isUserShift(shift) ? `user-shift-${shift.id}` : `shift-${shift.id}`;
}

/** The topic of a shift as shown: the user topic's name, else the label in effect. */
export function shiftTopic(shift: AnyShift): string {
  return isUserShift(shift) ? shift.user_topic_name : topicName(shift.topic_id, shift.topic_label);
}

export function shiftHref(shift: AnyShift): string {
  return isUserShift(shift) ? href.userShift(shift.run, shift.id) : href.shift(shift.run, shift.id);
}

/** The figures a signal was detected from, by type. */
export function keyFigures(
  shift: Pick<ShiftDetail, "signal_type" | "details" | "score" | "reference_period_start">,
): { label: string; value: string }[] {
  const d = shift.details as Record<string, number | string | undefined>;
  const number = (key: string, digits = 2) =>
    typeof d[key] === "number" ? decimal(d[key] as number, digits) : "-";
  const integer = (key: string) => (typeof d[key] === "number" ? count(d[key] as number) : "-");
  const reference = shift.reference_period_start ? date(shift.reference_period_start, "long") : "-";
  switch (shift.signal_type) {
    case "drift":
      return [
        { label: "Centroid distance", value: number("distance", 3) },
        {
          label: "Usual distance (mean ± sd)",
          value: `${number("mean", 3)} ± ${number("stddev", 3)}`,
        },
        { label: "Z-score", value: decimal(shift.score) },
        { label: "Compared with", value: reference },
      ];
    case "volume":
      return [
        { label: "Articles in the period", value: integer("articles") },
        { label: "Expected (mean ± sd)", value: `${number("mean", 1)} ± ${number("stddev", 1)}` },
        { label: "Z-score", value: decimal(shift.score) },
        {
          label: "Direction",
          value:
            d.direction === "increase"
              ? "Increase"
              : d.direction === "decrease"
                ? "Decrease"
                : String(d.direction ?? "-"),
        },
      ];
    case "birth":
      return [{ label: "Articles in the first period", value: integer("articles") }];
    case "death":
      return [
        { label: "Articles over its life", value: integer("articles") },
        { label: "Periods tracked", value: integer("periods") },
        { label: "Last period with articles", value: reference },
      ];
  }
}

import { Link, useParams, useSearchParams } from "react-router";

import { apiPath, SIGNAL_TYPES, type Page, type ShiftSummary, type SignalType } from "../api";
import { GroundingFlag, PageHeader, Pager, SignalBadge } from "../components/Bits";
import { Async, Empty } from "../components/States";
import { classificationName, count, day, decimal, signalName, topicName } from "../format";
import { href, intParam } from "../routes";
import { useApi } from "../useApi";

const LIMIT = 50;
const DATE = /^\d{4}-\d{2}-\d{2}$/;

export function ShiftsPage() {
  const { run = "" } = useParams();
  const [params, setParams] = useSearchParams();
  const types = params
    .getAll("type")
    .filter((t): t is SignalType => SIGNAL_TYPES.includes(t as SignalType));
  const topic = intParam(params, "topic");
  const since = DATE.test(params.get("since") ?? "") ? params.get("since") : null;
  const until = DATE.test(params.get("until") ?? "") ? params.get("until") : null;
  const order = params.get("order") === "asc" ? "asc" : "desc";
  const offset = intParam(params, "offset", 0);

  const shifts = useApi<Page<ShiftSummary>>(
    apiPath("/shifts", {
      run,
      type: types,
      topic_id: topic,
      since,
      until,
      order,
      limit: LIMIT,
      offset,
    }),
  );

  const update = (name: string, values: string[]) => {
    const next = new URLSearchParams(params);
    next.delete(name);
    for (const value of values) next.append(name, value);
    next.delete("offset");
    setParams(next);
  };
  const toggleType = (type: SignalType) =>
    update("type", types.includes(type) ? types.filter((t) => t !== type) : [...types, type]);

  return (
    <>
      <PageHeader title="Shifts" eyebrow={`Run ${run}`}>
        <p className="muted">
          Births, deaths, volume spikes and centroid drift, by the period of their onset.
        </p>
      </PageHeader>
      <div className="filters">
        <fieldset className="toggles">
          <legend>Type</legend>
          {SIGNAL_TYPES.map((type) => (
            <label key={type} className="toggle">
              <input
                type="checkbox"
                checked={types.includes(type)}
                onChange={() => toggleType(type)}
              />
              {signalName(type)}
            </label>
          ))}
        </fieldset>
        <label>
          <span>From</span>
          <input
            type="date"
            value={since ?? ""}
            onChange={(event) => update("since", event.target.value ? [event.target.value] : [])}
          />
        </label>
        <label>
          <span>To</span>
          <input
            type="date"
            value={until ?? ""}
            onChange={(event) => update("until", event.target.value ? [event.target.value] : [])}
          />
        </label>
        <label>
          <span>Order</span>
          <select
            value={order}
            onChange={(event) => update("order", event.target.value === "desc" ? [] : ["asc"])}
          >
            <option value="desc">Newest first</option>
            <option value="asc">Oldest first</option>
          </select>
        </label>
        {topic !== undefined && (
          <button type="button" className="button chip-button" onClick={() => update("topic", [])}>
            Topic {topic} <span aria-hidden="true">×</span>
            <span className="visually-hidden">(remove filter)</span>
          </button>
        )}
      </div>
      <Async state={shifts} label="Loading shifts">
        {(page) => (
          <>
            <p className="muted">
              {count(page.total)} {page.total === 1 ? "shift" : "shifts"}
            </p>
            {page.items.length === 0 ? (
              <Empty title="No shifts match these filters">
                <p>
                  Remove a filter or run <code>narrative-drift signals run</code>.
                </p>
              </Empty>
            ) : (
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Onset</th>
                      <th>Type</th>
                      <th>Topic</th>
                      <th className="num">Score</th>
                      <th className="hide-narrow">Interpretation</th>
                      <th className="hide-narrow">Grounding</th>
                    </tr>
                  </thead>
                  <tbody>
                    {page.items.map((shift) => (
                      <tr key={shift.id}>
                        <td className="nowrap">
                          <Link to={href.shift(run, shift.id)}>{day(shift.period_start)}</Link>
                        </td>
                        <td>
                          <SignalBadge type={shift.signal_type} />
                        </td>
                        <td>
                          <Link to={href.topic(run, shift.topic_id)}>
                            {topicName(shift.topic_id, shift.topic_label)}
                          </Link>
                        </td>
                        <td className="num">{decimal(shift.score)}</td>
                        <td className="hide-narrow">
                          {shift.interpreted ? (
                            classificationName(shift.classification)
                          ) : (
                            <span className="muted">Not interpreted</span>
                          )}
                        </td>
                        <td className="hide-narrow">
                          <GroundingFlag low={shift.low_grounding} />
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
            <Pager total={page.total} limit={page.limit} offset={page.offset} />
          </>
        )}
      </Async>
    </>
  );
}

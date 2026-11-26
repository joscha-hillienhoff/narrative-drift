import { useParams } from "react-router";

import type { TopicDetail, TopicDiagnostics, TopicPoint } from "../api";
import { BackButton, Band, Card, Keywords, Stat } from "../components/Bits";
import { Legend, TrendChart } from "../components/Charts";
import { Async, Empty } from "../components/States";
import { count, date, decimal, percent, topicName } from "../format";
import { href, runApi } from "../routes";
import { useApi } from "../useApi";
import { DriverTable } from "./ShiftAnalyticsPage";

const STABILITY = "var(--series-7)";
const OVERLAP = "var(--series-1)";

/** The checkpoints at which the topic's keyword list changed, with the terms that entered. */
function keywordChanges(history: TopicPoint[]) {
  const changes: { point: TopicPoint; entered: Set<string> }[] = [];
  let previous: Set<string> | null = null;
  for (const point of history) {
    const terms = new Set(point.keywords.map((k) => k.term));
    const same =
      previous !== null &&
      previous.size === terms.size &&
      [...terms].every((t) => previous?.has(t));
    if (!same) {
      const entered = new Set(previous === null ? [] : [...terms].filter((t) => !previous?.has(t)));
      changes.push({ point, entered });
    }
    previous = terms;
  }
  return changes;
}

function Analytics({
  diagnostics,
  topic,
}: {
  diagnostics: TopicDiagnostics;
  topic: TopicDetail | undefined;
}) {
  const { run, history } = diagnostics;
  const total = history.reduce((sum, p) => sum + p.article_count, 0);
  const spread = history.filter((p) => p.mean_distance !== null).at(-1);
  const stable = history.filter((p) => p.keyword_stability !== null).at(-1);
  const overlap = history.filter((p) => p.label_overlap !== null).at(-1);
  const changes = topic ? keywordChanges(topic.history).reverse() : [];
  const relabels = [...diagnostics.relabels].reverse();
  const threshold = percent(diagnostics.relabel_overlap);

  return (
    <>
      <Band>
        <div className="band-actions">
          <BackButton
            fallback={href.topic(run, diagnostics.topic_id)}
            label="Back to detail view"
          />
          <span className="pill pill-primary pill-static">Analytics</span>
        </div>
        <div className="band-title">
          <p className="eyebrow eyebrow-accent">Analyst view</p>
          <h1 className="display">{topicName(diagnostics.topic_id, diagnostics.label)}</h1>
          <p className="band-date">
            Clustering and model diagnostics · Topic #{diagnostics.topic_id}
          </p>
        </div>
      </Band>
      <div className="page stack">
        <dl className="grid-tiles">
          <Stat
            label="Articles"
            value={count(total)}
            detail={`over ${count(history.length)} ${history.length === 1 ? "checkpoint" : "checkpoints"}`}
          />
          <Stat
            label="Mean distance"
            value={spread ? decimal(spread.mean_distance, 3) : "-"}
            detail={
              spread ? `to the centre, ${date(spread.period_start, "medium")}` : "No articles"
            }
          />
          <Stat
            label="Keyword stability"
            value={stable ? percent(stable.keyword_stability) : "-"}
            detail={
              stable
                ? `against the previous period, ${date(stable.period_start, "medium")}`
                : "One period only"
            }
          />
          <Stat
            label="Label overlap"
            value={overlap ? percent(overlap.label_overlap) : "-"}
            detail={overlap ? `relabelled below ${threshold}` : "Not labelled"}
          />
        </dl>
        <div className="grid-2 grid-lg">
          <Card eyebrow="Trend" title="Keyword stability and label overlap">
            {history.length < 2 ? (
              <Empty title="Not enough periods for a trend." />
            ) : (
              <>
                <TrendChart
                  label="Keyword stability and label overlap per period"
                  periods={history.map((p) => p.period_start)}
                  domain="unit"
                  format={(v) => `${Math.round(v * 100)}%`}
                  series={[
                    {
                      name: "Keyword stability",
                      color: STABILITY,
                      values: history.map((p) => p.keyword_stability),
                    },
                    {
                      name: "Label overlap",
                      color: OVERLAP,
                      values: history.map((p) => p.label_overlap),
                    },
                  ]}
                />
                <Legend
                  items={[
                    { name: "Keyword stability", color: STABILITY },
                    { name: "Label overlap", color: OVERLAP },
                  ]}
                />
              </>
            )}
            <p className="note">
              Jaccard overlap of the top {diagnostics.keyword_count} keywords with the previous
              period, and with the keywords the label in effect was made from.
            </p>
          </Card>
          <Card eyebrow="History" title="Relabelling">
            {relabels.length === 0 ? (
              <Empty title="Not labelled yet." />
            ) : (
              <ol className="relabels">
                {relabels.map((r) => (
                  <li key={r.checkpoint_id} className="panel">
                    <div>
                      <strong>{date(r.period_start, "medium")}</strong>
                      <p className="note">
                        {r.previous_label === null
                          ? "First label"
                          : `Replaced "${r.previous_label}"`}
                        {" · "}
                        {r.label}
                      </p>
                    </div>
                    <div className="num">
                      <strong>
                        {r.previous_overlap === null ? "-" : percent(r.previous_overlap)}
                      </strong>
                      <p className="note">{r.previous_label === null ? "new" : "overlap before"}</p>
                    </div>
                  </li>
                ))}
              </ol>
            )}
          </Card>
        </div>
        <Card eyebrow="Model internals" title="Driver articles">
          <DriverTable diagnostics={diagnostics} run={run} />
        </Card>
        <Card eyebrow="Model internals" title="Keyword history">
          <p className="note">Periods in which the keyword list changed; new terms are marked.</p>
          {changes.length === 0 ? (
            <Empty title="No keywords" />
          ) : (
            <ol className="history">
              {changes.map(({ point, entered }) => (
                <li key={point.checkpoint_id}>
                  <time dateTime={point.period_start}>{date(point.period_start, "medium")}</time>
                  <Keywords keywords={point.keywords} highlight={entered} />
                </li>
              ))}
            </ol>
          )}
        </Card>
      </div>
    </>
  );
}

export function TopicAnalyticsPage() {
  const { run = "", topicId = "" } = useParams();
  const valid = /^\d+$/.test(topicId);
  const diagnostics = useApi<TopicDiagnostics>(
    valid ? runApi(run, `/topics/${topicId}/diagnostics`) : null,
  );
  const topic = useApi<TopicDetail>(valid ? runApi(run, `/topics/${topicId}`) : null);
  if (!valid) {
    return (
      <div className="page">
        <Empty title="Topic not found" />
      </div>
    );
  }
  return (
    <Async state={diagnostics} label="Loading diagnostics" page>
      {(data) => <Analytics diagnostics={data} topic={topic.data} />}
    </Async>
  );
}

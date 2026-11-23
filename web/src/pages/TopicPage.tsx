import { Link, useParams } from "react-router";

import { apiPath, type Page, type ShiftSummary, type TopicDetail, type TopicPoint } from "../api";
import { Keywords, PageHeader, SignalBadge, StatusBadge } from "../components/Bits";
import { Async, Empty } from "../components/States";
import { TimelineChart } from "../components/TimelineChart";
import { count, day, decimal, period, topicName, topicTitle } from "../format";
import { href, runApi } from "../routes";
import { useApi } from "../useApi";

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

function Topic({ topic, shifts }: { topic: TopicDetail; shifts: ShiftSummary[] | undefined }) {
  const latest = topic.history.at(-1);
  const total = topic.history.reduce((sum, p) => sum + p.article_count, 0);
  const indexOf = new Map(topic.history.map((p, i) => [p.checkpoint_id, i]));
  const name = topicName(topic.topic_id, topic.label);
  const changes = keywordChanges(topic.history);
  return (
    <>
      <PageHeader
        eyebrow={`Run ${topic.run} · topic ${topic.topic_id}`}
        title={topic.label ?? topicTitle(topic.topic_id, null, latest?.keywords ?? [])}
      >
        {topic.description && <p className="lead">{topic.description}</p>}
      </PageHeader>
      <dl className="facts">
        <div>
          <dt>Status</dt>
          <dd>{latest ? <StatusBadge status={latest.status} /> : "-"}</dd>
        </div>
        <div>
          <dt>Articles</dt>
          <dd>{count(total)}</dd>
        </div>
        {latest && topic.history[0] && (
          <div>
            <dt>Tracked</dt>
            <dd>{period(topic.history[0].period_start, latest.period_end)}</dd>
          </div>
        )}
        <div>
          <dt>Shifts</dt>
          <dd>{shifts ? count(shifts.length) : "-"}</dd>
        </div>
      </dl>

      <section aria-labelledby="volume">
        <h2 id="volume">Articles per checkpoint</h2>
        {topic.history.length === 0 ? (
          <Empty title="No checkpoints" />
        ) : (
          <div className="card">
            <TimelineChart
              title={`Articles per checkpoint for ${name}`}
              labels={topic.history.map((p) => day(p.period_start))}
              series={[
                {
                  id: topic.topic_id,
                  name,
                  slot: 1,
                  values: topic.history.map((p) => p.article_count),
                },
              ]}
              markers={(shifts ?? [])
                .filter((s) => indexOf.has(s.checkpoint_id))
                .map((s) => ({
                  id: s.id,
                  seriesId: topic.topic_id,
                  index: indexOf.get(s.checkpoint_id) ?? 0,
                  type: s.signal_type,
                  href: href.shift(topic.run, s.id),
                }))}
            />
          </div>
        )}
      </section>

      <section aria-labelledby="topic-shifts">
        <h2 id="topic-shifts">Shifts</h2>
        {shifts === undefined ? null : shifts.length === 0 ? (
          <Empty title="No shifts for this topic" />
        ) : (
          <ul className="plain-list">
            {shifts.map((s) => (
              <li key={s.id}>
                <SignalBadge type={s.signal_type} />{" "}
                <Link to={href.shift(topic.run, s.id)}>{day(s.period_start)}</Link>{" "}
                <span className="muted">score {decimal(s.score)}</span>
              </li>
            ))}
          </ul>
        )}
      </section>

      <section aria-labelledby="labels">
        <h2 id="labels">Label history</h2>
        {topic.labels.length === 0 ? (
          <Empty title="Not labelled">
            <p>
              Run <code>narrative-drift label</code> to name topics with an LLM.
            </p>
          </Empty>
        ) : (
          <ol className="history">
            {topic.labels.map((l) => (
              <li key={l.checkpoint_id}>
                <time dateTime={l.period_start}>{day(l.period_start)}</time>
                <div>
                  <strong>{l.label}</strong>
                  <p>{l.description}</p>
                </div>
              </li>
            ))}
          </ol>
        )}
      </section>

      <section aria-labelledby="keyword-history">
        <h2 id="keyword-history">Keyword history</h2>
        <p className="note">Checkpoints at which the keyword list changed; new terms are marked.</p>
        {changes.length === 0 ? (
          <Empty title="No keywords" />
        ) : (
          <ol className="history">
            {changes
              .slice()
              .reverse()
              .map(({ point, entered }) => (
                <li key={point.checkpoint_id}>
                  <time dateTime={point.period_start}>{day(point.period_start)}</time>
                  <Keywords keywords={point.keywords} highlight={entered} />
                </li>
              ))}
          </ol>
        )}
      </section>
    </>
  );
}

export function TopicPage() {
  const { run = "", topicId = "" } = useParams();
  const valid = /^\d+$/.test(topicId);
  const topic = useApi<TopicDetail>(valid ? runApi(run, `/topics/${topicId}`) : null);
  const shifts = useApi<Page<ShiftSummary>>(
    valid ? apiPath("/shifts", { run, topic_id: topicId, limit: 200 }) : null,
  );
  if (!valid) return <Empty title="Topic not found" />;
  return (
    <Async state={topic} label="Loading topic">
      {(data) => <Topic topic={data} shifts={shifts.data?.items} />}
    </Async>
  );
}

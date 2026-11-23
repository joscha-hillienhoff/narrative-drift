import { Link, useParams, useSearchParams } from "react-router";

import { apiPath, type Timeline, type TopicList } from "../api";
import { Keywords, PageHeader, Pager, StatusBadge } from "../components/Bits";
import { Async, Empty } from "../components/States";
import { count, period, topicTitle } from "../format";
import { href, intParam, runApi } from "../routes";
import { useApi } from "../useApi";

const LIMIT = 50;

export function TopicsPage() {
  const { run = "" } = useParams();
  const [params, setParams] = useSearchParams();
  const checkpoint = intParam(params, "checkpoint");
  const raw = params.get("status");
  const status = raw === "active" || raw === "retired" ? raw : null;
  const offset = intParam(params, "offset", 0);

  // The timeline lists the run's checkpoints for the picker.
  const timeline = useApi<Timeline>(runApi(run, "/timeline"));
  const topics = useApi<TopicList>(
    apiPath(runApi(run, "/topics"), {
      checkpoint_id: checkpoint,
      status,
      keywords: 8,
      limit: LIMIT,
      offset,
    }),
  );

  const update = (name: string, value: string | null) => {
    const next = new URLSearchParams(params);
    if (value === null) next.delete(name);
    else next.set(name, value);
    next.delete("offset");
    setParams(next);
  };

  return (
    <>
      <PageHeader title="Topics" eyebrow={`Run ${run}`}>
        <p className="muted">Topic states at one checkpoint, largest first.</p>
      </PageHeader>
      <div className="filters">
        <label>
          <span>Checkpoint</span>
          <select
            value={checkpoint ?? ""}
            onChange={(event) => update("checkpoint", event.target.value || null)}
            disabled={!timeline.data}
          >
            <option value="">Latest</option>
            {timeline.data?.checkpoints
              .slice()
              .reverse()
              .map((c) => (
                <option key={c.checkpoint_id} value={c.checkpoint_id}>
                  {period(c.period_start, c.period_end)}
                </option>
              ))}
          </select>
        </label>
        <label>
          <span>Status</span>
          <select
            value={status ?? ""}
            onChange={(event) => update("status", event.target.value || null)}
          >
            <option value="">All</option>
            <option value="active">Active</option>
            <option value="retired">Retired</option>
          </select>
        </label>
      </div>
      <Async state={topics} label="Loading topics">
        {(page) => (
          <>
            <p className="muted">
              {count(page.total)} {page.total === 1 ? "topic" : "topics"} at{" "}
              {period(page.checkpoint.period_start, page.checkpoint.period_end)}
            </p>
            {page.items.length === 0 ? (
              <Empty title="No topics at this checkpoint">
                <p>Try another checkpoint or status.</p>
              </Empty>
            ) : (
              <ol className="topic-list">
                {page.items.map((topic) => (
                  <li key={topic.topic_id} className="topic-row">
                    <div className="topic-head">
                      <Link to={href.topic(run, topic.topic_id)} className="topic-name">
                        {topicTitle(topic.topic_id, topic.label, topic.keywords)}
                      </Link>
                      <span className="topic-meta">
                        <span className="muted">#{topic.topic_id}</span>
                        {topic.status === "retired" && <StatusBadge status="retired" />}
                        <span>
                          <strong>{count(topic.article_count)}</strong>{" "}
                          <span className="muted">
                            {topic.article_count === 1 ? "article" : "articles"}
                          </span>
                        </span>
                      </span>
                    </div>
                    {topic.description && <p className="topic-description">{topic.description}</p>}
                    <Keywords keywords={topic.keywords} />
                  </li>
                ))}
              </ol>
            )}
            <Pager total={page.total} limit={page.limit} offset={page.offset} />
          </>
        )}
      </Async>
    </>
  );
}

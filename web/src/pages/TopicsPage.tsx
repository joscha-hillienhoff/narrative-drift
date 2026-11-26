import { Link, useParams } from "react-router";

import { apiPath, type Page, type TopicIndexEntry, type TopicStatus } from "../api";
import {
  Keywords,
  PageHeader,
  Pagination,
  Pill,
  SearchField,
  Stat,
  StatusBadge,
} from "../components/Bits";
import { Async, Empty } from "../components/States";
import { count, date, topicTitle } from "../format";
import { href, intParam, runApi } from "../routes";
import { useApi } from "../useApi";
import { useFilters } from "../useFilters";

const LIMIT = 20;
const STATUSES: (TopicStatus | null)[] = [null, "active", "retired"];
const STATUS_NAMES = { active: "Active", retired: "Retired" };

function TopicCard({ run, topic }: { run: string; topic: TopicIndexEntry }) {
  return (
    <li>
      <Link to={href.topic(run, topic.topic_id)} className="topic-card">
        <span className="badges">
          <StatusBadge status={topic.status} />
          <span className="muted">Topic #{topic.topic_id}</span>
        </span>
        <span className="topic-card-title">
          {topicTitle(topic.topic_id, topic.label, topic.keywords)}
        </span>
        {topic.description ? (
          <span className="topic-card-text">{topic.description}</span>
        ) : (
          <span className="topic-card-text placeholder">No description for this topic yet.</span>
        )}
        <Keywords keywords={topic.keywords} />
        <dl className="grid-stats card-stats">
          <Stat label="First detected" value={date(topic.first_period_start, "medium")} />
          <Stat label="Last detected" value={date(topic.last_period_start, "medium")} />
          <Stat label="Articles" value={count(topic.article_count)} />
          <Stat label="Shifts" value={count(topic.shifts)} />
        </dl>
      </Link>
    </li>
  );
}

export function TopicsPage() {
  const { run = "" } = useParams();
  const { params, set, reset } = useFilters();
  const q = params.get("q") ?? "";
  const raw = params.get("status");
  const status = raw === "active" || raw === "retired" ? raw : null;
  const offset = intParam(params, "offset", 0);
  const filtered = q !== "" || status !== null;
  const topics = useApi<Page<TopicIndexEntry>>(
    apiPath(runApi(run, "/topic-index"), {
      q: q || undefined,
      status,
      keywords: 8,
      limit: LIMIT,
      offset,
    }),
  );
  const total = topics.data?.total;

  return (
    <div className="page">
      <PageHeader
        eyebrow="Narratives"
        title="All topics"
        description="Every topic the streaming model found in this run, largest first: search them and filter by status."
        aside={total === undefined ? null : `${count(total)} ${total === 1 ? "topic" : "topics"}`}
      />
      <section className="card filters" aria-label="Filters">
        <SearchField
          value={q}
          placeholder="Label, description or keyword"
          onChange={(value) => set({ q: value })}
        />
        <div className="filter-row-2">
          <div className="filter-label">
            <span>Status</span>
            {filtered && (
              <button type="button" className="link-button" onClick={reset}>
                Reset filters
              </button>
            )}
          </div>
          <div className="pills" role="group" aria-label="Status">
            {STATUSES.map((s) => (
              <Pill key={s ?? "all"} pressed={status === s} onClick={() => set({ status: s })}>
                {s === null ? "All" : STATUS_NAMES[s]}
              </Pill>
            ))}
          </div>
        </div>
      </section>
      <div className="results">
        <Async state={topics} label="Loading topics">
          {(page) =>
            page.items.length === 0 ? (
              <Empty title="No topics found">
                <p>
                  {filtered
                    ? "Change the filters to see other topics."
                    : "This run has no topics yet."}
                </p>
              </Empty>
            ) : (
              <ul className="card-list" aria-label="Topics">
                {page.items.map((topic) => (
                  <TopicCard key={topic.topic_id} run={run} topic={topic} />
                ))}
              </ul>
            )
          }
        </Async>
      </div>
      {topics.data && <Pagination total={topics.data.total} limit={LIMIT} offset={offset} />}
    </div>
  );
}

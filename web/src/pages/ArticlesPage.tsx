import { Link, useParams } from "react-router";

import { apiPath, type Page, type RunArticle } from "../api";
import { PageHeader, Pagination, Pill, SearchField } from "../components/Bits";
import { Async, Empty } from "../components/States";
import { count, dateTime, excerpt, topicName } from "../format";
import { dateParam, href, intParam, runApi } from "../routes";
import { useApi } from "../useApi";
import { useFilters } from "../useFilters";
import { SortSelect, TopicSelect } from "./ShiftsPage";

const LIMIT = 20;

function ArticleCard({ run, article }: { run: string; article: RunArticle }) {
  return (
    <li className="article-card">
      <p className="article-card-meta">
        <span className="badge badge-source">{article.source}</span>
        <time dateTime={article.published_at}>{dateTime(article.published_at)}</time>
        <span>Article #{article.id}</span>
      </p>
      <h2 className="article-card-title">
        <Link to={href.article(run, article.id)} className="stretched">
          {article.title}
        </Link>
      </h2>
      {article.excerpt && <p className="article-card-text">{excerpt(article.excerpt)}</p>}
      <p className="article-card-chips">
        {article.topic_id === null ? (
          <span className="badge badge-outlier">
            <span className="dot" aria-hidden="true" />
            Outlier
          </span>
        ) : (
          <span className="badge">
            <span className="dot" aria-hidden="true" />
            {topicName(article.topic_id, article.topic_label)}
          </span>
        )}
      </p>
      <a className="above" href={article.url} target="_blank" rel="noreferrer noopener">
        Open the original article <span aria-hidden="true">↗</span>
      </a>
    </li>
  );
}

export function ArticlesPage() {
  const { run = "" } = useParams();
  const { params, set, reset } = useFilters();
  const q = params.get("q") ?? "";
  const topic = intParam(params, "topic");
  const since = dateParam(params, "since");
  const until = dateParam(params, "until");
  const outliers = params.get("outliers") === "1";
  const order = params.get("order") === "asc" ? "asc" : "desc";
  const offset = intParam(params, "offset", 0);
  const filtered =
    q !== "" ||
    topic !== undefined ||
    since !== null ||
    until !== null ||
    outliers ||
    order === "asc";

  const articles = useApi<Page<RunArticle>>(
    apiPath(runApi(run, "/articles"), {
      q: q || undefined,
      topic_id: topic,
      outliers: outliers ? "true" : undefined,
      since,
      until,
      order,
      limit: LIMIT,
      offset,
    }),
  );
  const total = articles.data?.total;

  return (
    <div className="page">
      <PageHeader
        eyebrow="Sources"
        title="All articles"
        description="Search the articles this run processed and narrow the list by topic, date or outlier status."
        aside={
          total === undefined ? null : `${count(total)} ${total === 1 ? "article" : "articles"}`
        }
      />
      <section className="card filters" aria-label="Filters">
        <div className="filter-row">
          <SearchField
            value={q}
            placeholder="Title, description or text"
            onChange={(value) => set({ q: value })}
          />
          <TopicSelect run={run} value={topic} onChange={(value) => set({ topic: value })} />
          <SortSelect value={order} onChange={(value) => set({ order: value })} />
        </div>
        <div className="filter-row-2 inline">
          <label className="field">
            <span>From</span>
            <input
              type="date"
              value={since ?? ""}
              max={until ?? undefined}
              onChange={(event) => set({ since: event.target.value || null })}
            />
          </label>
          <label className="field">
            <span>To</span>
            <input
              type="date"
              value={until ?? ""}
              min={since ?? undefined}
              onChange={(event) => set({ until: event.target.value || null })}
            />
          </label>
          <div className="field">
            <span>Outliers</span>
            <div className="pills" role="group" aria-label="Outliers">
              <Pill pressed={!outliers} onClick={() => set({ outliers: null })}>
                All
              </Pill>
              <Pill
                pressed={outliers}
                className="pill-outlier"
                onClick={() => set({ outliers: "1" })}
              >
                <span className="dot" aria-hidden="true" />
                Outliers only
              </Pill>
            </div>
          </div>
          {filtered && (
            <button type="button" className="link-button push" onClick={reset}>
              Reset filters
            </button>
          )}
        </div>
      </section>
      <div className="results">
        <Async state={articles} label="Loading articles">
          {(page) =>
            page.items.length === 0 ? (
              <Empty title="No articles found">
                <p>
                  {filtered
                    ? "Change the filters to see other articles."
                    : "This run has not processed any articles yet."}
                </p>
              </Empty>
            ) : (
              <ul className="card-list" aria-label="Articles">
                {page.items.map((article) => (
                  <ArticleCard key={article.id} run={run} article={article} />
                ))}
              </ul>
            )
          }
        </Async>
      </div>
      {articles.data && <Pagination total={articles.data.total} limit={LIMIT} offset={offset} />}
    </div>
  );
}

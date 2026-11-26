import { useParams } from "react-router";

import { apiPath, type Article, type ArticleAssignment, type ShiftSummary } from "../api";
import { BackButton, Band, Card, Keywords, Stat, TopicLink } from "../components/Bits";
import { ShiftCards } from "../components/ShiftCards";
import { Async, Empty, Loading } from "../components/States";
import { dateTime, topicName } from "../format";
import { href, runApi } from "../routes";
import { useAllPages, useApi } from "../useApi";

function Assignment({ run, articleId }: { run: string; articleId: number }) {
  const assignment = useApi<ArticleAssignment>(runApi(run, `/articles/${articleId}`));
  if (assignment.error?.status === 404) {
    return <p className="muted">This run did not process the article.</p>;
  }
  if (assignment.error) return <p className="muted">{assignment.error.message}</p>;
  if (!assignment.data) return <Loading label="Loading the topic" />;
  const { topic_id: topicId, topic_label: label } = assignment.data;
  return topicId === null ? (
    <span className="badge badge-outlier">
      <span className="dot" aria-hidden="true" />
      Outlier
    </span>
  ) : (
    <ul className="chips" aria-label="Topics">
      <li>
        <TopicLink to={href.topic(run, topicId)}>{topicName(topicId, label)}</TopicLink>
      </li>
    </ul>
  );
}

function ArticleView({ article, run }: { article: Article; run: string }) {
  const shifts = useAllPages<ShiftSummary>(
    apiPath("/shifts", { run, article_id: article.id, order: "desc" }),
  );
  return (
    <>
      <Band narrow>
        <div className="band-actions">
          <BackButton fallback={href.articles(run)} label="Back to articles" />
        </div>
        <div className="band-title">
          <div className="badges">
            <span className="badge badge-source">{article.source}</span>
            <span className="muted">Article #{article.id}</span>
          </div>
          <h1 className="display">{article.title}</h1>
          {article.description && <p className="lead">{article.description}</p>}
          <dl className="grid-2 tiles-pair">
            <Stat label="Published" value={dateTime(article.published_at)} />
            <Stat
              label="Source"
              value={
                <a href={article.url} target="_blank" rel="noreferrer noopener">
                  Open the original article <span aria-hidden="true">↗</span>
                </a>
              }
            />
          </dl>
        </div>
      </Band>
      <div className="page narrow stack">
        <Card eyebrow="Content" title="Full text">
          {(article.categories.length > 0 || article.keywords.length > 0) && (
            <dl className="facts">
              {article.categories.length > 0 && (
                <div>
                  <dt>Categories</dt>
                  <dd>
                    <Keywords keywords={article.categories} />
                  </dd>
                </div>
              )}
              {article.keywords.length > 0 && (
                <div>
                  <dt>Tags</dt>
                  <dd>
                    <Keywords keywords={article.keywords} />
                  </dd>
                </div>
              )}
            </dl>
          )}
          {article.clean_text ? (
            <div className="article-body">{article.clean_text}</div>
          ) : (
            <Empty title="No cleaned text yet" />
          )}
        </Card>
        <Card eyebrow="Assignment" title="Topic">
          <Assignment run={run} articleId={article.id} />
        </Card>
        <Card eyebrow="Events" title="Shifts with this article">
          {shifts.error ? (
            <p className="muted">{shifts.error.message}</p>
          ) : !shifts.data ? (
            <Loading label="Loading shifts" />
          ) : shifts.data.length === 0 ? (
            <Empty title="No shift is attributed to this article." />
          ) : (
            <ShiftCards shifts={shifts.data} rail={false} label="Shifts with this article" />
          )}
        </Card>
      </div>
    </>
  );
}

export function ArticlePage() {
  const { run = "", articleId = "" } = useParams();
  const valid = /^\d+$/.test(articleId);
  const article = useApi<Article>(valid ? `/articles/${articleId}` : null);
  if (!valid) {
    return (
      <div className="page">
        <Empty title="Article not found" />
      </div>
    );
  }
  return (
    <Async state={article} label="Loading article" page>
      {(data) => <ArticleView article={data} run={run} />}
    </Async>
  );
}

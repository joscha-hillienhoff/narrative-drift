import { useParams } from "react-router";

import type { Article } from "../api";
import { Keywords, PageHeader } from "../components/Bits";
import { Async, Empty } from "../components/States";
import { day } from "../format";
import { useApi } from "../useApi";

function ArticleView({ article }: { article: Article }) {
  return (
    <article className="article">
      <PageHeader eyebrow={`${article.source} · article ${article.id}`} title={article.title}>
        <p className="article-meta">
          <time dateTime={article.published_at}>{day(article.published_at)}</time>
          {" · "}
          <a href={article.url} target="_blank" rel="noreferrer noopener">
            Read at the source <span aria-hidden="true">↗</span>
          </a>
        </p>
      </PageHeader>
      {article.description && <p className="lead">{article.description}</p>}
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
    </article>
  );
}

export function ArticlePage() {
  const { articleId = "" } = useParams();
  const valid = /^\d+$/.test(articleId);
  const article = useApi<Article>(valid ? `/articles/${articleId}` : null);
  if (!valid) return <Empty title="Article not found" />;
  return (
    <Async state={article} label="Loading article">
      {(data) => <ArticleView article={data} />}
    </Async>
  );
}

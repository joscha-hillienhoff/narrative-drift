import { Link, Navigate, useParams } from "react-router";

import type { UserShiftDetail } from "../api";
import {
  BackButton,
  Band,
  Card,
  ClassificationBadge,
  SignalBadge,
  Stat,
  UserTopicBadge,
} from "../components/Bits";
import { NO_INTERPRETATION } from "../components/ShiftCards";
import { Async, Empty } from "../components/States";
import { count, date, dateTime, decimal } from "../format";
import { href } from "../routes";
import { keyFigures } from "../shifts";
import { useApi } from "../useApi";
import { KeywordChanges } from "./ShiftAnalyticsPage";
import { InterpretationCards } from "./ShiftPage";

function Shift({ shift }: { shift: UserShiftDetail }) {
  const topicHref = href.userTopic(shift.run, shift.user_topic_id);
  return (
    <>
      <Band>
        <div className="band-actions">
          <BackButton fallback={topicHref} />
          <Link className="pill" to={topicHref}>
            To topic
          </Link>
        </div>
        <div className="band-title">
          <div className="badges">
            <p className="eyebrow eyebrow-accent">Shift of your topic</p>
            <UserTopicBadge />
            <SignalBadge type={shift.signal_type} />
            <ClassificationBadge value={shift.classification} />
          </div>
          <h1 className="display">
            <Link to={topicHref} className="title-link">
              {shift.user_topic_name}
            </Link>
          </h1>
          <p className="band-date">
            {date(shift.period_start, "long")}
            {shift.last_period_start !== shift.period_start &&
              ` to ${date(shift.last_period_start, "long")}`}
          </p>
          <p className="lead">
            {shift.summary ??
              `${NO_INTERPRETATION} Detected from the articles matched to your topic, with a score of ${decimal(shift.score)}: the keyword changes and the articles below show what moved.`}
          </p>
        </div>
      </Band>
      <div className="page stack">
        <InterpretationCards interpretation={shift.interpretation} />

        <Card eyebrow="Key figures" title="What the detection is based on">
          <dl className="grid-stats">
            {keyFigures(shift).map((figure) => (
              <Stat key={figure.label} label={figure.label} value={figure.value} />
            ))}
          </dl>
        </Card>
        <Card eyebrow="Keywords" title="Keyword changes">
          <p className="note">
            Keywords of the matched articles whose c-TF-IDF weight changed most between the compared
            periods.
          </p>
          <KeywordChanges keywords={shift.keywords} />
        </Card>
        <section aria-labelledby="source-articles">
          <div className="section-head">
            <p className="eyebrow" id="source-articles">
              Source articles
            </p>
            <p className="muted">
              {count(shift.articles.length)} attributed{" "}
              {shift.articles.length === 1 ? "article" : "articles"}
            </p>
          </div>
          {shift.articles.length === 0 ? (
            <Empty title="No articles are attributed to this shift." />
          ) : (
            <ol className="grid-articles">
              {shift.articles.map((a) => (
                <li key={a.article_id}>
                  <Link className="article-tile" to={href.article(shift.run, a.article_id)}>
                    <span className="eyebrow eyebrow-accent">
                      #{a.rank} · {a.source}
                    </span>
                    <span className="article-tile-title">{a.title}</span>
                    <span className="muted">{dateTime(a.published_at)}</span>
                  </Link>
                </li>
              ))}
            </ol>
          )}
        </section>
      </div>
    </>
  );
}

export function UserShiftPage() {
  const { run = "", shiftId = "" } = useParams();
  const valid = /^\d+$/.test(shiftId);
  const shift = useApi<UserShiftDetail>(valid ? `/user-topic-shifts/${shiftId}` : null);
  if (!valid) {
    return (
      <div className="page">
        <Empty title="Shift not found" />
      </div>
    );
  }
  return (
    <Async state={shift} label="Loading shift" page>
      {(data) =>
        data.run === run ? (
          <Shift shift={data} />
        ) : (
          <Navigate to={href.userShift(data.run, data.id)} replace />
        )
      }
    </Async>
  );
}

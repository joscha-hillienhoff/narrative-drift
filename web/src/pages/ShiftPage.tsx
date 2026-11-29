import { Link, Navigate, useParams } from "react-router";

import type { Interpretation, ShiftDetail } from "../api";
import {
  BackButton,
  Band,
  Card,
  ClassificationBadge,
  GroundingFlag,
  SignalBadge,
  Stat,
} from "../components/Bits";
import { NO_INTERPRETATION } from "../components/ShiftCards";
import { Async, Empty } from "../components/States";
import { dateTime, date, topicName, count } from "../format";
import { href } from "../routes";
import { keyFigures } from "../shifts";
import { useApi } from "../useApi";

const NO_DESCRIPTION = "No description for this side of the shift.";

/** The narrative before and after a shift and the model's assessment, for either kind of topic. */
export function InterpretationCards({ interpretation }: { interpretation: Interpretation | null }) {
  const before = interpretation?.before_summary;
  const after = interpretation?.after_summary ?? interpretation?.summary;
  return (
    <>
      <div className="grid-2">
        <Card eyebrow="Narrative before">
          <p>{before ?? NO_DESCRIPTION}</p>
        </Card>
        <Card eyebrow="Narrative after" className="card-accent">
          <p>{after ?? NO_DESCRIPTION}</p>
        </Card>
      </div>

      {interpretation && (interpretation.classification || interpretation.justification) && (
        <Card className="card-violet" eyebrow="Model assessment">
          <div className="badges">
            <ClassificationBadge value={interpretation.classification} />
            <GroundingFlag
              low={interpretation.low_grounding}
              coverage={interpretation.term_coverage}
            />
          </div>
          {interpretation.justification && <p>{interpretation.justification}</p>}
          <p className="note">
            The classification is the model&apos;s judgement and is not checked; term coverage is
            the share of cited keywords found in the attributed articles.
          </p>
        </Card>
      )}
    </>
  );
}

function Shift({ shift }: { shift: ShiftDetail }) {
  const topic = topicName(shift.topic_id, shift.topic_label);
  const figures = keyFigures(shift);
  return (
    <>
      <Band>
        <div className="band-actions">
          <BackButton fallback={href.shifts(shift.run)} />
          <div className="band-actions-right">
            <Link className="pill" to={href.topic(shift.run, shift.topic_id)}>
              To topic
            </Link>
            <Link className="pill pill-tinted" to={href.shiftAnalytics(shift.run, shift.id)}>
              <span aria-hidden="true">▤</span> Analytics
            </Link>
          </div>
        </div>
        <div className="band-title">
          <div className="badges">
            <p className="eyebrow eyebrow-accent">Detailed analysis</p>
            <SignalBadge type={shift.signal_type} />
            <ClassificationBadge value={shift.classification} />
          </div>
          <h1 className="display">
            <Link to={href.topic(shift.run, shift.topic_id)} className="title-link">
              {topic}
            </Link>
          </h1>
          <p className="band-date">
            {date(shift.period_start, "long")}
            {shift.last_period_start !== shift.period_start &&
              ` to ${date(shift.last_period_start, "long")}`}
          </p>
          <p className="lead">{shift.summary ?? NO_INTERPRETATION}</p>
        </div>
      </Band>
      <div className="page stack">
        <InterpretationCards interpretation={shift.interpretation} />

        <Card eyebrow="Key figures" title="What the detection is based on">
          <dl className="grid-stats">
            {figures.map((figure) => (
              <Stat key={figure.label} label={figure.label} value={figure.value} />
            ))}
          </dl>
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

export function ShiftPage() {
  const { run = "", shiftId = "" } = useParams();
  const valid = /^\d+$/.test(shiftId);
  const shift = useApi<ShiftDetail>(valid ? `/shifts/${shiftId}` : null);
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
          <Navigate to={href.shift(data.run, data.id)} replace />
        )
      }
    </Async>
  );
}

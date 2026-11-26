import { useState } from "react";
import { Link, useParams, useSearchParams } from "react-router";

import {
  apiPath,
  sendJson,
  type Page,
  type TopicIndexEntry,
  type UserTopic,
  type UserTopicEntry,
  type UserTopicInput,
} from "../api";
import { Keywords, PageHeader, UserTopicBadge } from "../components/Bits";
import { Async, Empty } from "../components/States";
import { DeleteButton, UserTopicForm } from "../components/UserTopicForm";
import { count, term, topicTitle } from "../format";
import { href, runApi } from "../routes";
import { useApi } from "../useApi";

const EMPTY: UserTopicInput = { name: "", description: "", keywords: [] };
const SUGGESTIONS = 10;

/** The figures of a user topic in the run, or why there are none. */
function resultLine(topic: UserTopicEntry): string {
  const result = topic.result;
  if (result === null) return "Not computed in this run yet.";
  if (result.keyword_articles === 0) return "No article of this run contains a keyword yet.";
  return `${count(result.matched_articles)} matched ${result.matched_articles === 1 ? "article" : "articles"} (${count(result.keyword_articles)} with a keyword) · ${count(result.shifts)} ${result.shifts === 1 ? "shift" : "shifts"}`;
}

function UserTopicItem({
  run,
  topic,
  onChanged,
}: {
  run: string;
  topic: UserTopicEntry;
  onChanged: () => void;
}) {
  const [editing, setEditing] = useState(false);
  if (editing) {
    return (
      <li className="user-topic-item">
        <UserTopicForm
          initial={topic}
          submitLabel={`Save ${topic.name}`}
          onSubmit={(input) =>
            sendJson<UserTopic>("PUT", `/user-topics/${topic.id}`, input).then(() => {
              setEditing(false);
              onChanged();
            })
          }
          onCancel={() => setEditing(false)}
        />
      </li>
    );
  }
  return (
    <li className="user-topic-item">
      <div className="user-topic-head">
        <Link to={href.userTopic(run, topic.id)} className="user-topic-name">
          {topic.name}
        </Link>
        <UserTopicBadge />
      </div>
      {topic.description && <p className="muted">{topic.description}</p>}
      <Keywords keywords={topic.keywords} />
      <p className="note">{resultLine(topic)}</p>
      <div className="item-actions">
        <button type="button" className="pill" onClick={() => setEditing(true)}>
          Edit
        </button>
        <DeleteButton
          name={topic.name}
          onDelete={() => sendJson("DELETE", `/user-topics/${topic.id}`).then(onChanged)}
        />
      </div>
    </li>
  );
}

function Suggestions({
  run,
  taken,
  onAdd,
}: {
  run: string;
  taken: Set<string>;
  onAdd: (draft: UserTopicInput) => void;
}) {
  const topics = useApi<Page<TopicIndexEntry>>(
    apiPath(runApi(run, "/topic-index"), { keywords: 5, limit: SUGGESTIONS }),
  );
  return (
    <Async state={topics} label="Loading the detected topics">
      {(page) => {
        const items = page.items
          .map((t) => ({ topic: t, title: topicTitle(t.topic_id, t.label, t.keywords) }))
          .filter(({ title }) => !taken.has(title.toLowerCase()));
        return items.length === 0 ? (
          <Empty title="No detected topics to suggest." />
        ) : (
          <ul className="suggestions" aria-label="Suggested topics">
            {items.map(({ topic, title }) => (
              <li key={topic.topic_id} className="suggestion">
                <div>
                  <Link to={href.topic(run, topic.topic_id)} className="suggestion-title">
                    {title}
                  </Link>
                  {topic.description && <p className="note">{topic.description}</p>}
                  <Keywords keywords={topic.keywords} />
                </div>
                <button
                  type="button"
                  className="pill"
                  aria-label={`Add ${title}`}
                  onClick={() =>
                    onAdd({
                      name: title,
                      description: topic.description ?? "",
                      keywords: topic.keywords.slice(0, 3).map((k) => term(k.term)),
                    })
                  }
                >
                  Add
                </button>
              </li>
            ))}
          </ul>
        );
      }}
    </Async>
  );
}

export function TopicManagementPage() {
  const { run = "" } = useParams();
  const [params] = useSearchParams();
  const topics = useApi<Page<UserTopicEntry>>(
    apiPath("/user-topics", { run, keywords: 5, limit: 200 }),
  );
  // The form is keyed by `drafts`, so that a new suggestion replaces what it holds.
  const [draft, setDraft] = useState<UserTopicInput | null>(params.has("new") ? EMPTY : null);
  const [drafts, setDrafts] = useState(0);
  const [notice, setNotice] = useState<string | null>(null);
  const open = (next: UserTopicInput) => {
    setDraft(next);
    setDrafts((n) => n + 1);
    setNotice(null);
  };
  const create = (input: UserTopicInput) =>
    sendJson<UserTopic>("POST", "/user-topics", input).then((created) => {
      setDraft(null);
      setNotice(`${created.name} was created and matched in every run.`);
      topics.reload();
    });
  const taken = new Set(topics.data?.items.map((t) => t.name.toLowerCase()) ?? []);
  const total = topics.data?.total;

  return (
    <div className="page">
      <PageHeader
        eyebrow="Monitoring"
        title="Topic management"
        description="Define topics of your own by a name and keywords. Every run matches its articles to them and detects their shifts, beside the topics the model found."
        aside={
          <Link className="pill" to={href.timeline(run)}>
            <span aria-hidden="true">←</span> Timeline
          </Link>
        }
      />
      <div className="manage-grid">
        <section className="card" aria-labelledby="your-topics">
          <div className="card-head">
            <div>
              <p className="eyebrow">Your topics</p>
              <h2 id="your-topics">Topics you follow</h2>
              <p className="note">
                They appear in the topics, on the timeline and with their own shifts.
              </p>
            </div>
            {total !== undefined && <span className="badge">{count(total)} defined</span>}
          </div>
          {draft === null ? (
            <button type="button" className="pill pill-primary" onClick={() => open(EMPTY)}>
              + New topic
            </button>
          ) : (
            <div className="panel">
              <UserTopicForm
                key={drafts}
                initial={draft}
                submitLabel="Create topic"
                onSubmit={create}
                onCancel={() => setDraft(null)}
              />
            </div>
          )}
          {notice && (
            <p className="notice" role="status">
              {notice}
            </p>
          )}
          <Async state={topics} label="Loading your topics">
            {(page) =>
              page.items.length === 0 ? (
                <Empty title="No topics of your own yet.">
                  <p>Create one, or add one of the suggested topics.</p>
                </Empty>
              ) : (
                <ul className="user-topic-list" aria-label="Your topics">
                  {page.items.map((topic) => (
                    <UserTopicItem
                      key={`${topic.id} ${topic.updated_at}`}
                      run={run}
                      topic={topic}
                      onChanged={topics.reload}
                    />
                  ))}
                </ul>
              )
            }
          </Async>
        </section>
        <section className="card" aria-labelledby="suggested-topics">
          <div className="card-head">
            <div>
              <p className="eyebrow">Suggestions</p>
              <h2 id="suggested-topics">Suggested topics</h2>
              <p className="note">
                The largest topics the model found in this run. Add one to follow it under your own
                name and keywords.
              </p>
            </div>
          </div>
          <Suggestions run={run} taken={taken} onAdd={open} />
        </section>
      </div>
    </div>
  );
}

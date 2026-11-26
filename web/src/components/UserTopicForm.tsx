import { useId, useState, type FormEvent } from "react";

import { ApiError, type UserTopicInput } from "../api";

/** The keywords of a comma- or line-separated text, trimmed and without empty ones. */
function parseKeywords(text: string): string[] {
  return text
    .split(/[,\n]/)
    .map((keyword) => keyword.trim())
    .filter((keyword) => keyword !== "");
}

function message(error: unknown): string {
  return error instanceof ApiError ? error.message : "The topic could not be saved.";
}

/** The form that creates or edits a user topic: its name, keywords and description. */
export function UserTopicForm({
  initial = { name: "", description: "", keywords: [] },
  submitLabel,
  onSubmit,
  onCancel,
}: {
  initial?: UserTopicInput;
  submitLabel: string;
  onSubmit: (input: UserTopicInput) => Promise<unknown>;
  onCancel?: () => void;
}) {
  const id = useId();
  const [name, setName] = useState(initial.name);
  const [keywords, setKeywords] = useState(initial.keywords.join(", "));
  const [description, setDescription] = useState(initial.description);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const submit = (event: FormEvent) => {
    event.preventDefault();
    const input: UserTopicInput = {
      name: name.trim(),
      description: description.trim(),
      keywords: parseKeywords(keywords),
    };
    if (input.name === "") return setError("Give the topic a name.");
    if (input.keywords.length === 0) return setError("Give the topic at least one keyword.");
    setBusy(true);
    setError(null);
    onSubmit(input).then(
      () => setBusy(false),
      (reason: unknown) => {
        setBusy(false);
        setError(message(reason));
      },
    );
  };

  return (
    <form className="topic-form" onSubmit={submit} aria-label={submitLabel} noValidate>
      <label className="field">
        <span>Name</span>
        <input
          type="text"
          name="name"
          value={name}
          maxLength={80}
          aria-required="true"
          onChange={(event) => setName(event.target.value)}
        />
      </label>
      <div className="field-group">
        <label className="field">
          <span>Keywords</span>
          <input
            type="text"
            name="keywords"
            value={keywords}
            placeholder="e.g. battery, charging station"
            aria-required="true"
            aria-describedby={`${id}-keywords`}
            onChange={(event) => setKeywords(event.target.value)}
          />
        </label>
        <span className="note" id={`${id}-keywords`}>
          Separated by commas. Articles containing one of them, as a whole word or phrase, belong to
          the topic, and so do articles close to them in meaning.
        </span>
      </div>
      <label className="field">
        <span>Description</span>
        <textarea
          name="description"
          value={description}
          maxLength={500}
          rows={2}
          onChange={(event) => setDescription(event.target.value)}
        />
      </label>
      {error && (
        <p className="form-error" role="alert">
          {error}
        </p>
      )}
      <div className="form-actions">
        <button type="submit" className="pill pill-primary" disabled={busy}>
          {busy ? "Saving..." : submitLabel}
        </button>
        {onCancel && (
          <button type="button" className="pill" onClick={onCancel} disabled={busy}>
            Cancel
          </button>
        )}
      </div>
      {busy && (
        <p className="note" role="status">
          Matching the articles of every run, which can take a few seconds.
        </p>
      )}
    </form>
  );
}

/** A delete button that asks for confirmation first. */
export function DeleteButton({
  name,
  onDelete,
}: {
  name: string;
  onDelete: () => Promise<unknown>;
}) {
  const [asking, setAsking] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  if (!asking) {
    return (
      <button type="button" className="pill pill-danger" onClick={() => setAsking(true)}>
        Delete
      </button>
    );
  }
  const confirm = () => {
    setBusy(true);
    onDelete().catch((reason: unknown) => {
      setBusy(false);
      setError(reason instanceof ApiError ? reason.message : "The topic could not be deleted.");
    });
  };
  return (
    <span className="confirm" role="group" aria-label={`Delete ${name}`}>
      <span>Delete {name} and its results?</span>
      <button type="button" className="pill pill-danger-solid" onClick={confirm} disabled={busy}>
        {busy ? "Deleting..." : "Delete"}
      </button>
      <button type="button" className="pill" onClick={() => setAsking(false)} disabled={busy}>
        Keep
      </button>
      {error && (
        <span className="form-error" role="alert">
          {error}
        </span>
      )}
    </span>
  );
}

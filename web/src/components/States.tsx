import type { ReactNode } from "react";

import type { ApiState } from "../useApi";

export function Loading({ label = "Loading" }: { label?: string }) {
  return (
    <p className="state" role="status">
      <span className="spinner" aria-hidden="true" />
      {label}...
    </p>
  );
}

export function ErrorState({
  message,
  title = "Something went wrong.",
  onRetry,
}: {
  message: string;
  title?: string;
  onRetry?: () => void;
}) {
  return (
    <div className="state state-error" role="alert">
      <p>
        <strong>{title}</strong> {message}
      </p>
      {onRetry && (
        <button type="button" className="button" onClick={onRetry}>
          Try again
        </button>
      )}
    </div>
  );
}

export function Empty({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="state state-empty">
      <p>
        <strong>{title}</strong>
      </p>
      {children}
    </div>
  );
}

/**
 * Renders the loading and error states of `state`, and `children` once its data arrived. With
 * `page`, the states sit in the page column, for views whose content spans the full width.
 */
export function Async<T>({
  state,
  children,
  label,
  page = false,
}: {
  state: ApiState<T>;
  children: (data: T) => ReactNode;
  label?: string;
  page?: boolean;
}) {
  let placeholder: ReactNode = null;
  if (state.error) {
    placeholder =
      state.error.status === 404 ? (
        <ErrorState title="Not found." message={`The API reports: ${state.error.message}.`} />
      ) : (
        <ErrorState message={state.error.message} onRetry={state.reload} />
      );
  } else if (state.data === undefined) {
    placeholder = <Loading label={label} />;
  }
  if (placeholder !== null) return page ? <div className="page">{placeholder}</div> : placeholder;
  return <>{children(state.data as T)}</>;
}

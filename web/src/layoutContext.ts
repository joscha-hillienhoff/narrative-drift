import { useOutletContext } from "react-router";

import type { RunSummary } from "./api";
import type { ApiState } from "./useApi";

export interface LayoutContext {
  runs: ApiState<RunSummary[]>;
  /** The run in the URL, else the run seen last, else the run named `default`, else the first. */
  run: string | null;
}

export function useLayout(): LayoutContext {
  return useOutletContext<LayoutContext>();
}

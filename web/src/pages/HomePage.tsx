import { Navigate } from "react-router";

import { Async, Empty } from "../components/States";
import { useLayout } from "../layoutContext";
import { href } from "../routes";

export function HomePage() {
  const { runs, run } = useLayout();
  return (
    <div className="page">
      <Async state={runs} label="Loading runs">
        {(items) =>
          items.length > 0 && run !== null ? (
            <Navigate to={href.timeline(run)} replace />
          ) : (
            <Empty title="No topic runs yet">
              <p>
                Ingest articles and run the pipeline first, for example{" "}
                <code>narrative-drift topics run</code> and <code>narrative-drift signals run</code>
                .
              </p>
            </Empty>
          )
        }
      </Async>
    </div>
  );
}

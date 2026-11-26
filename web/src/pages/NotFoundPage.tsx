import { Link } from "react-router";

import { Empty } from "../components/States";

export function NotFoundPage() {
  return (
    <div className="page">
      <Empty title="Page not found">
        <p>
          <Link to="/">Go to the start page</Link>
        </p>
      </Empty>
    </div>
  );
}

import { Navigate, Route, Routes, useParams } from "react-router";

import { Layout } from "./Layout";
import { ArticlePage } from "./pages/ArticlePage";
import { HomePage } from "./pages/HomePage";
import { NotFoundPage } from "./pages/NotFoundPage";
import { ShiftPage } from "./pages/ShiftPage";
import { ShiftsPage } from "./pages/ShiftsPage";
import { SystemPage } from "./pages/SystemPage";
import { TimelinePage } from "./pages/TimelinePage";
import { TopicPage } from "./pages/TopicPage";
import { TopicsPage } from "./pages/TopicsPage";

function RunIndex() {
  const { run = "" } = useParams();
  return <Navigate to={`/runs/${encodeURIComponent(run)}/topics`} replace />;
}

export function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<HomePage />} />
        <Route path="runs/:run" element={<RunIndex />} />
        <Route path="runs/:run/topics" element={<TopicsPage />} />
        <Route path="runs/:run/topics/:topicId" element={<TopicPage />} />
        <Route path="runs/:run/timeline" element={<TimelinePage />} />
        <Route path="runs/:run/shifts" element={<ShiftsPage />} />
        <Route path="runs/:run/shifts/:shiftId" element={<ShiftPage />} />
        <Route path="articles/:articleId" element={<ArticlePage />} />
        <Route path="system" element={<SystemPage />} />
        <Route path="*" element={<NotFoundPage />} />
      </Route>
    </Routes>
  );
}

import { Navigate, Route, Routes, useParams } from "react-router";

import { Layout } from "./Layout";
import { useLayout } from "./layoutContext";
import { AnalystPage } from "./pages/AnalystPage";
import { ArticlePage } from "./pages/ArticlePage";
import { ArticlesPage } from "./pages/ArticlesPage";
import { BriefingPage } from "./pages/BriefingPage";
import { HomePage } from "./pages/HomePage";
import { NotFoundPage } from "./pages/NotFoundPage";
import { ShiftAnalyticsPage } from "./pages/ShiftAnalyticsPage";
import { ShiftPage } from "./pages/ShiftPage";
import { ShiftsPage } from "./pages/ShiftsPage";
import { TimelinePage } from "./pages/TimelinePage";
import { TopicAnalyticsPage } from "./pages/TopicAnalyticsPage";
import { TopicManagementPage } from "./pages/TopicManagementPage";
import { TopicPage } from "./pages/TopicPage";
import { TopicsPage } from "./pages/TopicsPage";
import { UserShiftPage } from "./pages/UserShiftPage";
import { UserTopicPage } from "./pages/UserTopicPage";
import { href } from "./routes";

function RunIndex() {
  const { run = "" } = useParams();
  return <Navigate to={href.timeline(run)} replace />;
}

/** Earlier paths outside a run, kept working: they open in the current run. */
function InRun({ to }: { to: (run: string) => string }) {
  const { run } = useLayout();
  return run === null ? <HomePage /> : <Navigate to={to(run)} replace />;
}

function LegacyArticle() {
  const { articleId = "" } = useParams();
  return /^\d+$/.test(articleId) ? (
    <InRun to={(run) => href.article(run, Number(articleId))} />
  ) : (
    <NotFoundPage />
  );
}

export function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<HomePage />} />
        <Route path="runs/:run" element={<RunIndex />} />
        <Route path="runs/:run/timeline" element={<TimelinePage />} />
        <Route path="runs/:run/briefings" element={<BriefingPage />} />
        <Route path="runs/:run/briefings/:day" element={<BriefingPage />} />
        <Route path="runs/:run/shifts" element={<ShiftsPage />} />
        <Route path="runs/:run/shifts/:shiftId" element={<ShiftPage />} />
        <Route path="runs/:run/shifts/:shiftId/analytics" element={<ShiftAnalyticsPage />} />
        <Route path="runs/:run/shifts/user/:shiftId" element={<UserShiftPage />} />
        <Route path="runs/:run/topics" element={<TopicsPage />} />
        <Route path="runs/:run/topics/:topicId" element={<TopicPage />} />
        <Route path="runs/:run/topics/:topicId/analytics" element={<TopicAnalyticsPage />} />
        <Route path="runs/:run/user-topics" element={<TopicManagementPage />} />
        <Route path="runs/:run/user-topics/:userTopicId" element={<UserTopicPage />} />
        <Route path="runs/:run/articles" element={<ArticlesPage />} />
        <Route path="runs/:run/articles/:articleId" element={<ArticlePage />} />
        <Route path="runs/:run/analyst" element={<AnalystPage />} />
        <Route path="articles/:articleId" element={<LegacyArticle />} />
        <Route path="system" element={<InRun to={href.analyst} />} />
        <Route path="*" element={<NotFoundPage />} />
      </Route>
    </Routes>
  );
}

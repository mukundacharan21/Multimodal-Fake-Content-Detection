import { lazy, Suspense } from "react";
import { BrowserRouter, Route, Routes } from "react-router-dom";
import { AppShell } from "@/layouts/AppShell";
import { Skeleton } from "@/components/ui/skeleton";
import Landing from "@/pages/Landing";

const Dashboard = lazy(() => import("@/pages/Dashboard"));
const TextPage = lazy(() => import("@/pages/TextPage"));
const ImagePage = lazy(() => import("@/pages/ImagePage"));
const VideoPage = lazy(() => import("@/pages/VideoPage"));
const HistoryPage = lazy(() => import("@/pages/HistoryPage"));
const AnalysisPage = lazy(() => import("@/pages/AnalysisPage"));
const CombinedPage = lazy(() => import("@/pages/CombinedPage"));
const CrossModalPage = lazy(() => import("@/pages/CrossModalPage"));
const ModelsPage = lazy(() => import("@/pages/ModelsPage"));
const NotFound = lazy(() => import("@/pages/NotFound"));

function Loading() {
  return (
    <div className="mx-auto max-w-7xl space-y-4 px-6 py-10">
      <Skeleton className="h-10 w-1/3" />
      <Skeleton className="h-64" />
    </div>
  );
}

export default function App() {
  return (
    <BrowserRouter>
      <Suspense fallback={<Loading />}>
        <Routes>
          <Route element={<AppShell />}>
            <Route index element={<Landing />} />
            <Route path="dashboard" element={<Dashboard />} />
            <Route path="text" element={<TextPage />} />
            <Route path="image" element={<ImagePage />} />
            <Route path="video" element={<VideoPage />} />
            <Route path="combined" element={<CombinedPage />} />
            <Route path="cross-modal" element={<CrossModalPage />} />
            <Route path="history" element={<HistoryPage />} />
            <Route path="analysis/:id" element={<AnalysisPage />} />
            <Route path="models" element={<ModelsPage />} />
            <Route path="*" element={<NotFound />} />
          </Route>
        </Routes>
      </Suspense>
    </BrowserRouter>
  );
}

import { lazy, Suspense, type ReactNode } from "react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";

import { AppLayout } from "../components/layout/AppLayout";
import { LoadingState } from "../components/feedback/LoadingState";
import { useAuth } from "../features/auth/AuthContext";
import { LoginPage } from "../features/auth/LoginPage";
import { ProtectedRoute } from "../features/auth/ProtectedRoute";
import { AnalysesPage } from "../features/analyses/AnalysesPage";
import { AnalysisDetailPage } from "../features/analyses/AnalysisDetailPage";
import { DetectionDetailPage } from "../features/analyses/DetectionDetailPage";
import { DetectionsPage } from "../features/detections/DetectionsPage";
import { MaintenancePage } from "../features/maintenance/MaintenancePage";
import { SystemPage } from "../features/system/SystemPage";
import { SettingsPage } from "../features/settings/SettingsPage";
import { UsersPage } from "../features/users/UsersPage";

// Chart- and map-heavy pages are split into separate chunks.
const DashboardPage = lazy(() =>
  import("../features/dashboard/DashboardPage").then((m) => ({ default: m.DashboardPage })),
);
const MapPage = lazy(() => import("../features/map/MapPage").then((m) => ({ default: m.MapPage })));
const ReportsPage = lazy(() =>
  import("../features/reports/ReportsPage").then((m) => ({ default: m.ReportsPage })),
);

function Lazy({ children }: { children: ReactNode }) {
  return <Suspense fallback={<LoadingState message="Sayfa yükleniyor..." />}>{children}</Suspense>;
}

function ProtectedShell() {
  const { user, isLoading, logout, isLoggingOut } = useAuth();

  if (isLoading || !user) {
    return <LoadingState fullScreen message="Oturum yükleniyor..." />;
  }

  return <AppLayout user={user} onLogout={() => void logout()} loggingOut={isLoggingOut} />;
}

export function AppRoutes() {
  return (
    <Routes>
      <Route path="/login" element={<LoginPage />} />

      <Route
        element={
          <ProtectedRoute>
            <ProtectedShell />
          </ProtectedRoute>
        }
      >
        <Route path="/" element={<Lazy><DashboardPage /></Lazy>} />
        <Route path="/detections" element={<DetectionsPage />} />
        <Route path="/detections/:detectionId" element={<DetectionDetailPage />} />
        <Route path="/map" element={<Lazy><MapPage /></Lazy>} />
        <Route path="/live-analysis" element={<AnalysesPage />} />
        <Route path="/live-analysis/:sessionId" element={<AnalysisDetailPage />} />
        <Route path="/maintenance" element={<MaintenancePage />} />
        <Route path="/reports" element={<Lazy><ReportsPage /></Lazy>} />
        <Route path="/system" element={<SystemPage />} />
        <Route
          path="/users"
          element={
            <ProtectedRoute allowedRoles={["ADMIN"]}>
              <UsersPage />
            </ProtectedRoute>
          }
        />
        <Route
          path="/settings"
          element={
            <ProtectedRoute allowedRoles={["ADMIN"]}>
              <SettingsPage />
            </ProtectedRoute>
          }
        />
      </Route>

      <Route path="*" element={<Navigate to="/" replace />} />
    </Routes>
  );
}

export function AppRouter() {
  return (
    <BrowserRouter>
      <AppRoutes />
    </BrowserRouter>
  );
}

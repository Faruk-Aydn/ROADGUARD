import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";

import { AppLayout } from "../components/layout/AppLayout";
import { LoadingState } from "../components/feedback/LoadingState";
import { useAuth } from "../features/auth/AuthContext";
import { LoginPage } from "../features/auth/LoginPage";
import { ProtectedRoute } from "../features/auth/ProtectedRoute";
import { AnalysesPage } from "../features/analyses/AnalysesPage";
import { AnalysisDetailPage } from "../features/analyses/AnalysisDetailPage";
import { DetectionDetailPage } from "../features/analyses/DetectionDetailPage";
import { DashboardPage } from "../features/dashboard/DashboardPage";
import { ModulePage } from "../features/placeholders/ModulePage";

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
        <Route path="/" element={<DashboardPage />} />
        <Route path="/detections" element={<ModulePage moduleKey="detections" />} />
        <Route path="/detections/:detectionId" element={<DetectionDetailPage />} />
        <Route path="/map" element={<ModulePage moduleKey="map" />} />
        <Route path="/live-analysis" element={<AnalysesPage />} />
        <Route path="/live-analysis/:sessionId" element={<AnalysisDetailPage />} />
        <Route path="/maintenance" element={<ModulePage moduleKey="maintenance" />} />
        <Route path="/reports" element={<ModulePage moduleKey="reports" />} />
        <Route path="/system" element={<ModulePage moduleKey="system" />} />
        <Route
          path="/users"
          element={
            <ProtectedRoute allowedRoles={["ADMIN"]}>
              <ModulePage moduleKey="users" />
            </ProtectedRoute>
          }
        />
        <Route
          path="/settings"
          element={
            <ProtectedRoute allowedRoles={["ADMIN"]}>
              <ModulePage moduleKey="settings" />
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

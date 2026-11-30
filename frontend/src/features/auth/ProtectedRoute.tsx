import type { ReactNode } from "react";
import { Link, Navigate, useLocation } from "react-router-dom";
import { Lock } from "lucide-react";

import { ErrorState } from "../../components/feedback/ErrorState";
import { LoadingState } from "../../components/feedback/LoadingState";
import { Card } from "../../components/ui/Card";
import type { UserRole } from "../../types/auth";
import { useAuth } from "./AuthContext";

export interface ProtectedRouteProps {
  children: ReactNode;
  allowedRoles?: UserRole[];
}

export function ProtectedRoute({ children, allowedRoles }: ProtectedRouteProps) {
  const { user, isLoading, sessionError, retrySessionCheck } = useAuth();
  const location = useLocation();

  if (isLoading) {
    return <LoadingState fullScreen message="Oturum doğrulanıyor..." />;
  }

  if (sessionError) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-[var(--rg-bg)] p-4">
        <div className="w-full max-w-lg">
          <ErrorState
            title="Oturum Doğrulaması Başarısız"
            code={sessionError.code}
            message={sessionError.message}
            onRetry={retrySessionCheck}
          />
        </div>
      </div>
    );
  }

  if (!user) {
    return <Navigate to="/login" state={{ from: location }} replace />;
  }

  if (allowedRoles && !allowedRoles.includes(user.role)) {
    return (
      <Card className="mx-auto max-w-lg">
        <div className="flex items-start gap-3">
          <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-lg bg-red-50 text-[#DC2626]">
            <Lock className="h-5 w-5" aria-hidden="true" />
          </div>
          <div>
            <h2 className="text-base font-semibold text-[var(--rg-text-primary)]">
              403 — Yetkisiz Erişim
            </h2>
            <p className="mt-1 text-sm text-[var(--rg-text-secondary)]">
              Bu sayfayı görüntülemek için Sistem Yöneticisi (ADMIN) yetkisi gereklidir.
            </p>
            <Link
              to="/"
              className="mt-4 inline-flex h-9 items-center rounded-lg bg-[var(--rg-blue)] px-3.5 text-xs font-medium text-white hover:bg-blue-700"
            >
              Dashboard&apos;a Dön
            </Link>
          </div>
        </div>
      </Card>
    );
  }

  return <>{children}</>;
}

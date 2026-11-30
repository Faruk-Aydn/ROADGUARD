import { useQuery } from "@tanstack/react-query";
import { Activity, Database, RefreshCw, ShieldCheck } from "lucide-react";

import { EmptyState } from "../../components/feedback/EmptyState";
import { ErrorState } from "../../components/feedback/ErrorState";
import { LoadingState } from "../../components/feedback/LoadingState";
import { RoleBadge } from "../../components/ui/Badge";
import { Button } from "../../components/ui/Button";
import { Card, CardDescription, CardHeader, CardTitle } from "../../components/ui/Card";
import { getSystemHealth } from "../../services/apiClient";
import { useAuth } from "../auth/AuthContext";

export function DashboardPage() {
  const { user } = useAuth();
  const healthQuery = useQuery({
    queryKey: ["system", "health"],
    queryFn: getSystemHealth,
    staleTime: 30_000,
    retry: false,
  });

  return (
    <div className="space-y-6">
      <Card>
        <CardHeader>
          <div>
            <CardTitle>Sistem ve Altyapı Durumu</CardTitle>
            <CardDescription>
              Gerçek zamanlı /api/v1/system/health ve aktif oturum doğrulaması
            </CardDescription>
          </div>
          <Button
            variant="secondary"
            size="sm"
            loading={healthQuery.isFetching}
            icon={<RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />}
            onClick={() => void healthQuery.refetch()}
          >
            Yenile
          </Button>
        </CardHeader>

        {healthQuery.isLoading && <LoadingState message="Sistem durumu sorgulanıyor..." />}

        {healthQuery.isError && (
          <ErrorState
            title="Sistem Durumu Alınamadı"
            message={healthQuery.error.message}
            onRetry={() => void healthQuery.refetch()}
          />
        )}

        {healthQuery.data && (
          <div className="grid gap-4 md:grid-cols-3">
            <div className="rounded-lg border border-[var(--rg-border)] bg-[var(--rg-bg)] p-4">
              <div className="flex items-center justify-between">
                <span className="text-xs font-medium text-[var(--rg-text-secondary)]">
                  Backend Servisi
                </span>
                <Activity className="h-4 w-4 text-[var(--rg-teal)]" aria-hidden="true" />
              </div>
              <p className="mt-2 text-lg font-bold text-[var(--rg-text-primary)]">
                {healthQuery.data.status === "ok" ? "Çalışıyor" : "Kısmi Çalışma"}
              </p>
              <p className="mt-1 text-xs text-[var(--rg-text-secondary)]">
                {healthQuery.data.service} v{healthQuery.data.version}
              </p>
            </div>

            <div className="rounded-lg border border-[var(--rg-border)] bg-[var(--rg-bg)] p-4">
              <div className="flex items-center justify-between">
                <span className="text-xs font-medium text-[var(--rg-text-secondary)]">
                  PostgreSQL Veritabanı
                </span>
                <Database
                  className={`h-4 w-4 ${
                    healthQuery.data.database.status === "connected"
                      ? "text-[#16A34A]"
                      : "text-[#DC2626]"
                  }`}
                  aria-hidden="true"
                />
              </div>
              <p className="mt-2 text-lg font-bold text-[var(--rg-text-primary)]">
                {healthQuery.data.database.status === "connected" ? "Bağlı" : "Erişilemiyor"}
              </p>
              <p className="mt-1 text-xs text-[var(--rg-text-secondary)]">
                {healthQuery.data.database.detail ?? "Canlı SELECT 1 doğrulaması başarılı"}
              </p>
            </div>

            {user && (
              <div className="rounded-lg border border-[var(--rg-border)] bg-[var(--rg-bg)] p-4">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-medium text-[var(--rg-text-secondary)]">
                    Aktif Oturum
                  </span>
                  <ShieldCheck className="h-4 w-4 text-[var(--rg-blue)]" aria-hidden="true" />
                </div>
                <p className="mt-2 truncate text-lg font-bold text-[var(--rg-text-primary)]">
                  {user.name}
                </p>
                <div className="mt-1.5 flex items-center gap-2">
                  <RoleBadge role={user.role} />
                </div>
              </div>
            )}
          </div>
        )}
      </Card>

      <Card>
        <CardHeader>
          <div>
            <CardTitle>Operasyonel Özet ve Grafikler</CardTitle>
            <CardDescription>
              Tespit KPI değerleri, trend grafikleri ve son olaylar
            </CardDescription>
          </div>
        </CardHeader>
        <EmptyState
          title="Henüz tespit ve KPI verisi bulunmuyor"
          description="Dashboard KPI kartları ve trend grafikleri A6 (Backend API) ve A8 aşamalarında gerçek PostgreSQL verileriyle bağlanacaktır; A2 aşamasında sahte veya örnek sayı üretilmemektedir."
        />
      </Card>
    </div>
  );
}

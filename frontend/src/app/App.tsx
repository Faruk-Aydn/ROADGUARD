import { useCallback, useEffect, useState } from "react";
import { Activity, AlertCircle, CheckCircle2, Database, RefreshCw, Shield } from "lucide-react";

import { ApiError, getSystemHealth, type SystemHealthResponse } from "../services/apiClient";

type HealthState =
  | { kind: "loading" }
  | { kind: "error"; message: string; code: string }
  | { kind: "ready"; data: SystemHealthResponse };

export function App() {
  const [state, setState] = useState<HealthState>({ kind: "loading" });

  const checkHealth = useCallback(async () => {
    setState({ kind: "loading" });
    try {
      const data = await getSystemHealth();
      setState({ kind: "ready", data });
    } catch (err) {
      if (err instanceof ApiError) {
        setState({ kind: "error", message: err.message, code: err.code });
      } else {
        setState({
          kind: "error",
          message: "Sistem durumu kontrol edilirken beklenmeyen bir hata oluştu.",
          code: "UNKNOWN_ERROR",
        });
      }
    }
  }, []);

  useEffect(() => {
    void checkHealth();
  }, [checkHealth]);

  return (
    <div className="min-h-screen bg-[var(--rg-bg)] text-[var(--rg-text-primary)]">
      <header className="flex h-16 items-center justify-between border-b border-[var(--rg-border)] bg-[var(--rg-navy)] px-7 text-white">
        <div className="flex items-center gap-3">
          <Shield className="h-5 w-5 text-[#60a5fa]" aria-hidden="true" />
          <span className="text-base font-semibold tracking-tight">RoadGuard</span>
          <span className="rounded bg-[var(--rg-navy-hover)] px-2 py-0.5 text-xs font-medium text-slate-200">
            Aşama A1 — Altyapı İskeleti
          </span>
        </div>
        <button
          type="button"
          onClick={() => void checkHealth()}
          className="inline-flex items-center gap-2 rounded-lg bg-[var(--rg-blue)] px-3.5 py-2 text-xs font-medium text-white transition-colors hover:bg-blue-700"
        >
          <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
          Yeniden Kontrol Et
        </button>
      </header>

      <main className="mx-auto max-w-4xl px-7 py-8">
        <div className="rounded-[var(--rg-card-radius)] border border-[var(--rg-border)] bg-[var(--rg-surface)] p-5 shadow-xs">
          <div className="mb-4 flex items-center justify-between border-b border-[var(--rg-border)] pb-3">
            <div>
              <h1 className="text-xl font-bold text-[var(--rg-text-primary)]">
                Sistem Altyapı Doğrulaması
              </h1>
              <p className="mt-0.5 text-xs text-[var(--rg-text-secondary)]">
                Backend API (/api/v1/system/health) ve PostgreSQL bağlantı durumu
              </p>
            </div>
            <Activity className="h-5 w-5 text-[var(--rg-teal)]" aria-hidden="true" />
          </div>

          {state.kind === "loading" && (
            <p className="text-sm text-[var(--rg-text-secondary)]">
              Sistem sağlık durumu kontrol ediliyor...
            </p>
          )}

          {state.kind === "error" && (
            <div
              role="alert"
              className="flex items-start gap-3 rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-[#DC2626]"
            >
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
              <div>
                <p className="font-semibold">Backend Bağlantısı Kurulamadı ({state.code})</p>
                <p className="mt-1 text-xs text-red-700">{state.message}</p>
              </div>
            </div>
          )}

          {state.kind === "ready" && (
            <div className="grid gap-4 sm:grid-cols-2">
              <div className="rounded-lg border border-[var(--rg-border)] p-4">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-medium text-[var(--rg-text-secondary)]">
                    Backend Servisi
                  </span>
                  <CheckCircle2
                    className={`h-4 w-4 ${
                      state.data.status === "ok" ? "text-[#16A34A]" : "text-[#D97706]"
                    }`}
                    aria-hidden="true"
                  />
                </div>
                <p className="mt-2 text-lg font-semibold">
                  {state.data.status === "ok" ? "Çalışıyor" : "Kısmi Çalışma (Degraded)"}
                </p>
                <p className="mt-1 text-xs text-[var(--rg-text-secondary)]">
                  {state.data.service} v{state.data.version}
                </p>
              </div>

              <div className="rounded-lg border border-[var(--rg-border)] p-4">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-medium text-[var(--rg-text-secondary)]">
                    PostgreSQL Veritabanı
                  </span>
                  <Database
                    className={`h-4 w-4 ${
                      state.data.database.status === "connected"
                        ? "text-[#16A34A]"
                        : "text-[#DC2626]"
                    }`}
                    aria-hidden="true"
                  />
                </div>
                <p className="mt-2 text-lg font-semibold">
                  {state.data.database.status === "connected" ? "Bağlı" : "Erişilemiyor"}
                </p>
                <p className="mt-1 text-xs text-[var(--rg-text-secondary)]">
                  {state.data.database.detail ?? "Gerçek SELECT 1 sorgusu doğrulandı"}
                </p>
              </div>
            </div>
          )}
        </div>
      </main>
    </div>
  );
}
export default App;

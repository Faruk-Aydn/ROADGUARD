import { useQuery } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { Bell, ChevronDown, LogOut, Menu, RefreshCw, User as UserIcon } from "lucide-react";

import { DAMAGE_TYPE_LABELS, formatDateTime } from "../../lib/format";
import { getDashboardSummary, type SystemHealthResponse } from "../../services/apiClient";
import type { UserPublic } from "../../types/auth";
import { EmptyState } from "../feedback/EmptyState";
import { RoleBadge } from "../ui/Badge";

export interface HeaderProps {
  pageTitle: string;
  user: UserPublic;
  health?: SystemHealthResponse;
  healthLoading?: boolean;
  healthError?: boolean;
  onRefreshHealth: () => void;
  onOpenMobileMenu: () => void;
  onLogout: () => void;
}

export function Header({
  pageTitle,
  user,
  health,
  healthLoading = false,
  healthError = false,
  onRefreshHealth,
  onOpenMobileMenu,
  onLogout,
}: HeaderProps) {
  const [notifOpen, setNotifOpen] = useState(false);
  // Open critical damage is the actionable alert for maintenance teams.
  const alertsQuery = useQuery({
    queryKey: ["dashboard", "summary", "alerts"],
    queryFn: () => getDashboardSummary({ priority_level: "CRITICAL" }),
    refetchInterval: 60_000,
    retry: false,
  });
  const alertCount = alertsQuery.data?.critical_open ?? 0;
  const alerts = alertsQuery.data?.critical ?? [];
  const [userMenuOpen, setUserMenuOpen] = useState(false);
  const headerActionsRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const handleOutside = (e: MouseEvent) => {
      if (headerActionsRef.current && !headerActionsRef.current.contains(e.target as Node)) {
        setNotifOpen(false);
        setUserMenuOpen(false);
      }
    };
    const handleEscape = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setNotifOpen(false);
        setUserMenuOpen(false);
      }
    };
    document.addEventListener("mousedown", handleOutside);
    window.addEventListener("keydown", handleEscape);
    return () => {
      document.removeEventListener("mousedown", handleOutside);
      window.removeEventListener("keydown", handleEscape);
    };
  }, []);

  const connectionBadge = (() => {
    if (healthLoading) {
      return { dot: "bg-slate-400", text: "Kontrol ediliyor", tone: "text-[var(--rg-text-secondary)] border-slate-200 bg-slate-50" };
    }
    if (healthError || !health) {
      return { dot: "bg-[#DC2626]", text: "Bağlantı Yok", tone: "text-[#DC2626] border-red-200 bg-red-50" };
    }
    if (health.status === "ok" && health.database.status === "connected") {
      return { dot: "bg-[#16A34A]", text: "Sistem Bağlı", tone: "text-[#16A34A] border-green-200 bg-green-50" };
    }
    return { dot: "bg-[#D97706]", text: "Kısmi Bağlantı", tone: "text-[#D97706] border-amber-200 bg-amber-50" };
  })();

  return (
    <header className="sticky top-0 z-30 flex h-16 items-center justify-between border-b border-[var(--rg-border)] bg-white px-4 sm:px-7">
      <div className="flex min-w-0 items-center gap-3">
        <button
          type="button"
          onClick={onOpenMobileMenu}
          aria-label="Navigasyon menüsünü aç"
          className="inline-flex h-9 w-9 items-center justify-center rounded-lg border border-[var(--rg-border)] text-[var(--rg-text-primary)] hover:bg-slate-50 lg:hidden"
        >
          <Menu className="h-5 w-5" aria-hidden="true" />
        </button>

        <div className="min-w-0">
          <nav aria-label="İçerik yolu" className="hidden items-center gap-1.5 text-xs text-[var(--rg-text-secondary)] sm:flex">
            <span>RoadGuard</span>
            <span aria-hidden="true">/</span>
            <span className="font-medium text-[var(--rg-text-primary)]">{pageTitle}</span>
          </nav>
          <h1 className="truncate text-base font-bold text-[var(--rg-text-primary)] sm:text-lg">
            {pageTitle}
          </h1>
        </div>
      </div>

      <div ref={headerActionsRef} className="relative flex items-center gap-2 sm:gap-3">
        <button
          type="button"
          onClick={onRefreshHealth}
          title="Backend ve veritabanı bağlantı durumunu yenile"
          className={`inline-flex items-center gap-2 rounded-full border px-2.5 py-1 text-xs font-medium transition-opacity hover:opacity-85 ${connectionBadge.tone}`}
        >
          <span className={`h-2 w-2 rounded-full ${connectionBadge.dot}`} aria-hidden="true" />
          <span className="hidden sm:inline">{connectionBadge.text}</span>
          <RefreshCw className={`h-3 w-3 ${healthLoading ? "animate-spin" : ""}`} aria-hidden="true" />
        </button>

        <div className="relative">
          <button
            type="button"
            aria-label="Bildirimler"
            aria-expanded={notifOpen}
            onClick={() => {
              setNotifOpen((prev) => !prev);
              setUserMenuOpen(false);
            }}
            className="relative inline-flex h-9 w-9 items-center justify-center rounded-lg border border-[var(--rg-border)] bg-white text-[var(--rg-text-secondary)] hover:bg-slate-50 hover:text-[var(--rg-text-primary)]"
          >
            <Bell className="h-4 w-4" aria-hidden="true" />
            {alertCount > 0 && (
              <span className="absolute -top-1 -right-1 flex h-4 min-w-4 items-center justify-center rounded-full bg-[#DC2626] px-1 text-[10px] font-bold text-white">
                {alertCount > 99 ? "99+" : alertCount}
              </span>
            )}
          </button>

          {notifOpen && (
            <div
              role="region"
              aria-label="Bildirim paneli"
              className="absolute right-0 mt-2 w-72 rounded-[var(--rg-card-radius)] border border-[var(--rg-border)] bg-white p-3 shadow-lg sm:w-80"
            >
              <p className="mb-2 text-xs font-semibold text-[var(--rg-text-primary)]">Bildirimler</p>
              {alerts.length === 0 ? (
                <EmptyState
                  compact
                  title="Henüz yeni bildirim bulunmuyor"
                  description="Bakım bekleyen kritik hasar yok."
                />
              ) : (
                <>
                  <p className="mb-2 text-xs text-[var(--rg-text-secondary)]">
                    {alertCount} kritik hasar bakım bekliyor
                  </p>
                  <ul className="space-y-1.5">
                    {alerts.map((d) => (
                      <li key={d.id}>
                        <Link
                          to={`/detections/${d.id}`}
                          onClick={() => setNotifOpen(false)}
                          className="flex justify-between rounded-md border border-red-100 bg-red-50/60 px-2.5 py-1.5 text-xs hover:bg-red-50"
                        >
                          <span className="font-semibold text-[#991B1B]">
                            #{d.id} {DAMAGE_TYPE_LABELS[d.damage_type] ?? d.damage_type}
                          </span>
                          <span className="text-[var(--rg-text-secondary)]">{formatDateTime(d.detected_at)}</span>
                        </Link>
                      </li>
                    ))}
                  </ul>
                  <Link
                    to="/detections?priority_level=CRITICAL&sort=priority_score:desc"
                    onClick={() => setNotifOpen(false)}
                    className="mt-2 block text-center text-xs font-semibold text-[var(--rg-blue)] hover:underline"
                  >
                    Tüm kritik hasarlar
                  </Link>
                </>
              )}
            </div>
          )}
        </div>

        <div className="relative">
          <button
            type="button"
            aria-label="Kullanıcı menüsü"
            aria-expanded={userMenuOpen}
            onClick={() => {
              setUserMenuOpen((prev) => !prev);
              setNotifOpen(false);
            }}
            className="inline-flex h-9 items-center gap-2 rounded-lg border border-[var(--rg-border)] bg-white px-2.5 text-xs font-medium text-[var(--rg-text-primary)] hover:bg-slate-50"
          >
            <span className="flex h-6 w-6 items-center justify-center rounded-full bg-[var(--rg-blue-light)] text-[var(--rg-blue)]">
              <UserIcon className="h-3.5 w-3.5" aria-hidden="true" />
            </span>
            <span className="hidden max-w-[120px] truncate md:inline">{user.name}</span>
            <ChevronDown className="h-3.5 w-3.5 text-[var(--rg-text-secondary)]" aria-hidden="true" />
          </button>

          {userMenuOpen && (
            <div
              role="menu"
              aria-label="Kullanıcı profili"
              className="absolute right-0 mt-2 w-64 rounded-[var(--rg-card-radius)] border border-[var(--rg-border)] bg-white p-3 shadow-lg"
            >
              <div className="border-b border-[var(--rg-border)] pb-3">
                <p className="truncate text-sm font-semibold text-[var(--rg-text-primary)]">{user.name}</p>
                <p className="truncate text-xs text-[var(--rg-text-secondary)]">{user.email}</p>
                <div className="mt-2">
                  <RoleBadge role={user.role} />
                </div>
              </div>
              <button
                type="button"
                role="menuitem"
                onClick={() => {
                  setUserMenuOpen(false);
                  onLogout();
                }}
                className="mt-2 flex w-full items-center gap-2 rounded-lg px-2.5 py-2 text-xs font-medium text-[#DC2626] hover:bg-red-50"
              >
                <LogOut className="h-4 w-4" aria-hidden="true" />
                <span>Çıkış Yap</span>
              </button>
            </div>
          )}
        </div>
      </div>
    </header>
  );
}

import { useEffect } from "react";
import { NavLink } from "react-router-dom";
import { ChevronLeft, ChevronRight, LogOut, Shield, X } from "lucide-react";

import type { UserPublic } from "../../types/auth";
import { getNavigationForRole } from "./navigation";

export interface SidebarProps {
  user: UserPublic;
  collapsed: boolean;
  mobileOpen: boolean;
  onToggleCollapse: () => void;
  onCloseMobile: () => void;
  onLogout: () => void;
  loggingOut?: boolean;
}

export function Sidebar({
  user,
  collapsed,
  mobileOpen,
  onToggleCollapse,
  onCloseMobile,
  onLogout,
  loggingOut = false,
}: SidebarProps) {
  const navItems = getNavigationForRole(user.role);

  useEffect(() => {
    if (!mobileOpen) return;
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        onCloseMobile();
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [mobileOpen, onCloseMobile]);

  const navContent = (isMobileDrawer: boolean) => {
    const showLabels = isMobileDrawer || !collapsed;
    return (
      <div className="flex h-full flex-col bg-[var(--rg-navy)] text-slate-200 select-none">
        <div className="flex h-16 items-center justify-between border-b border-white/10 px-4">
          <div className="flex items-center gap-2.5 overflow-hidden">
            <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-[var(--rg-blue)] text-white">
              <Shield className="h-5 w-5" aria-hidden="true" />
            </div>
            {showLabels && (
              <div className="min-w-0">
                <p className="truncate text-sm font-bold tracking-tight text-white">RoadGuard</p>
                <p className="truncate text-[11px] text-slate-400">Altyapı Yönetimi</p>
              </div>
            )}
          </div>

          {isMobileDrawer ? (
            <button
              type="button"
              onClick={onCloseMobile}
              aria-label="Menüyü kapat"
              className="rounded-lg p-1.5 text-slate-300 hover:bg-[var(--rg-navy-hover)] hover:text-white"
            >
              <X className="h-5 w-5" aria-hidden="true" />
            </button>
          ) : (
            <button
              type="button"
              onClick={onToggleCollapse}
              aria-label={collapsed ? "Menüyü genişlet" : "Menüyü daralt"}
              aria-expanded={!collapsed}
              className="hidden rounded-lg p-1.5 text-slate-300 hover:bg-[var(--rg-navy-hover)] hover:text-white lg:inline-flex"
            >
              {collapsed ? (
                <ChevronRight className="h-4 w-4" aria-hidden="true" />
              ) : (
                <ChevronLeft className="h-4 w-4" aria-hidden="true" />
              )}
            </button>
          )}
        </div>

        <nav aria-label="Ana navigasyon" className="flex-1 space-y-1 overflow-y-auto px-3 py-4">
          {navItems.map((item) => {
            const Icon = item.icon;
            return (
              <NavLink
                key={item.id}
                to={item.path}
                end={item.path === "/"}
                onClick={isMobileDrawer ? onCloseMobile : undefined}
                title={!showLabels ? item.label : undefined}
                className={({ isActive }) =>
                  [
                    "flex items-center gap-3 rounded-lg px-3 py-2.5 text-[13px] font-medium transition-colors",
                    !showLabels ? "justify-center px-2" : "",
                    isActive
                      ? "bg-[var(--rg-blue)] text-white shadow-xs"
                      : "text-slate-300 hover:bg-[var(--rg-navy-hover)] hover:text-white",
                  ].join(" ")
                }
              >
                <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
                {showLabels && <span className="truncate">{item.label}</span>}
              </NavLink>
            );
          })}
        </nav>

        <div className="border-t border-white/10 p-3">
          {showLabels && (
            <div className="mb-2.5 rounded-lg bg-white/5 px-3 py-2">
              <p className="truncate text-xs font-semibold text-white">{user.name}</p>
              <p className="truncate text-[11px] text-slate-400">
                {user.role === "ADMIN" ? "Sistem Yöneticisi" : "Saha Operatörü"} • v0.1.0
              </p>
            </div>
          )}
          <button
            type="button"
            disabled={loggingOut}
            onClick={onLogout}
            title={!showLabels ? "Çıkış Yap" : undefined}
            className={[
              "flex w-full items-center gap-2.5 rounded-lg px-3 py-2 text-xs font-medium text-slate-300 transition-colors",
              "hover:bg-[var(--rg-navy-hover)] hover:text-white disabled:opacity-50",
              !showLabels ? "justify-center px-2" : "",
            ].join(" ")}
          >
            <LogOut className="h-4 w-4 shrink-0" aria-hidden="true" />
            {showLabels && <span>Çıkış Yap</span>}
          </button>
        </div>
      </div>
    );
  };

  return (
    <>
      <aside
        aria-label="Masaüstü yan menü"
        style={{ width: collapsed ? "var(--rg-sidebar-collapsed-width)" : "var(--rg-sidebar-width)" }}
        className="hidden shrink-0 transition-[width] duration-200 lg:block"
      >
        <div className="sticky top-0 h-screen">{navContent(false)}</div>
      </aside>

      {mobileOpen && (
        <div className="fixed inset-0 z-40 flex lg:hidden" role="dialog" aria-modal="true" aria-label="Mobil navigasyon">
          <div
            className="fixed inset-0 bg-slate-900/50"
            onClick={onCloseMobile}
            aria-hidden="true"
          />
          <aside className="relative z-10 h-full w-[250px] shadow-xl">{navContent(true)}</aside>
        </div>
      )}
    </>
  );
}

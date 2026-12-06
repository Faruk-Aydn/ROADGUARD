import { useState } from "react";
import { Outlet, useLocation } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";

import { getSystemHealth } from "../../services/apiClient";
import type { UserPublic } from "../../types/auth";
import { Header } from "./Header";
import { findNavItemByPath } from "./navigation";
import { Sidebar } from "./Sidebar";

export interface AppLayoutProps {
  user: UserPublic;
  onLogout: () => void;
  loggingOut?: boolean;
}

export function AppLayout({ user, onLogout, loggingOut = false }: AppLayoutProps) {
  const [collapsed, setCollapsed] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);
  const location = useLocation();

  const healthQuery = useQuery({
    queryKey: ["system", "health"],
    queryFn: getSystemHealth,
    staleTime: 30_000,
    retry: false,
  });

  const activeNav = findNavItemByPath(location.pathname);
  // Pages reached from inside a section (not in the PRD sidebar order) name themselves.
  const pageTitle = location.pathname.startsWith("/maintenance")
    ? "Bakım Planı"
    : (activeNav?.label ?? "RoadGuard");

  return (
    <div className="flex min-h-screen bg-[var(--rg-bg)] text-[var(--rg-text-primary)]">
      <Sidebar
        user={user}
        collapsed={collapsed}
        mobileOpen={mobileOpen}
        onToggleCollapse={() => setCollapsed((prev) => !prev)}
        onCloseMobile={() => setMobileOpen(false)}
        onLogout={onLogout}
        loggingOut={loggingOut}
      />

      <div className="flex min-w-0 flex-1 flex-col">
        <Header
          pageTitle={pageTitle}
          user={user}
          health={healthQuery.data}
          healthLoading={healthQuery.isFetching}
          healthError={healthQuery.isError}
          onRefreshHealth={() => void healthQuery.refetch()}
          onOpenMobileMenu={() => setMobileOpen(true)}
          onLogout={onLogout}
        />

        <main className="flex-1 px-4 py-6 sm:px-7">
          <div className="mx-auto max-w-[1440px]">
            <Outlet />
          </div>
        </main>
      </div>
    </div>
  );
}

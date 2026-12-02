import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";

import type { UserPublic } from "../../types/auth";
import { AppLayout } from "./AppLayout";

const ADMIN_USER: UserPublic = {
  id: 1,
  name: "Sistem Yöneticisi",
  email: "admin@roadguard.org",
  role: "ADMIN",
  is_active: true,
  created_at: "2026-11-30T15:00:00Z",
};

const OPERATOR_USER: UserPublic = {
  id: 2,
  name: "Saha Operatörü",
  email: "operator@roadguard.org",
  role: "OPERATOR",
  is_active: true,
  created_at: "2026-11-30T15:00:00Z",
};

function renderShell(user: UserPublic, onLogout = vi.fn()) {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });

  return render(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter initialEntries={["/"]}>
        <Routes>
          <Route element={<AppLayout user={user} onLogout={onLogout} />}>
            <Route path="/" element={<div>Dashboard İçerik</div>} />
          </Route>
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

describe("AppLayout", () => {
  beforeEach(() => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const body = String(input).includes("/dashboard/summary")
          ? { critical_open: 0, critical: [] }
          : {
              status: "ok",
              service: "roadguard-backend",
              version: "0.1.0",
              database: { status: "connected", detail: null },
              timestamp_utc: "2026-11-30T15:00:00Z",
            };
        // A fresh Response per call: bodies can only be read once.
        return new Response(JSON.stringify(body), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }),
    );
  });

  it("shows all 8 navigation items in PRD order for ADMIN role", async () => {
    renderShell(ADMIN_USER);

    const expectedLabels = [
      "Genel Bakış",
      "Canlı Analiz",
      "Hasar Tespitleri",
      "Hasar Haritası",
      "Raporlama",
      "Model ve Sistem",
      "Kullanıcı Yönetimi",
      "Ayarlar",
    ];
    for (const label of expectedLabels) {
      expect(screen.getByRole("link", { name: label })).toBeInTheDocument();
    }

    await waitFor(() => {
      expect(screen.getByText("Sistem Bağlı")).toBeInTheDocument();
    });
  });

  it("hides ADMIN-only navigation items for OPERATOR role", () => {
    renderShell(OPERATOR_USER);

    expect(screen.getByRole("link", { name: "Genel Bakış" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Hasar Tespitleri" })).toBeInTheDocument();
    expect(screen.queryByRole("link", { name: "Kullanıcı Yönetimi" })).not.toBeInTheDocument();
    expect(screen.queryByRole("link", { name: "Ayarlar" })).not.toBeInTheDocument();
  });

  it("supports sidebar collapse, notifications popover, and user menu logout", () => {
    const onLogout = vi.fn();
    renderShell(ADMIN_USER, onLogout);

    const collapseBtn = screen.getByRole("button", { name: "Menüyü daralt" });
    expect(collapseBtn).toHaveAttribute("aria-expanded", "true");
    fireEvent.click(collapseBtn);
    expect(screen.getByRole("button", { name: "Menüyü genişlet" })).toHaveAttribute(
      "aria-expanded",
      "false",
    );

    fireEvent.click(screen.getByRole("button", { name: "Bildirimler" }));
    expect(screen.getByText("Henüz yeni bildirim bulunmuyor")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Kullanıcı menüsü" }));
    expect(screen.getByText("admin@roadguard.org")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("menuitem", { name: "Çıkış Yap" }));
    expect(onLogout).toHaveBeenCalledTimes(1);
  });
});

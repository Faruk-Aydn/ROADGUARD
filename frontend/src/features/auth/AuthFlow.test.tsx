import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { AppRoutes } from "../../app/router";
import type { UserPublic } from "../../types/auth";
import { AuthProvider } from "./AuthContext";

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

const HEALTH_PAYLOAD = {
  status: "ok",
  service: "roadguard-backend",
  version: "0.1.0",
  database: { status: "connected", detail: null },
  timestamp_utc: "2026-11-30T15:00:00Z",
};

function renderWithRouter(initialPath = "/") {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });

  return render(
    <QueryClientProvider client={queryClient}>
      <AuthProvider>
        <MemoryRouter initialEntries={[initialPath]}>
          <AppRoutes />
        </MemoryRouter>
      </AuthProvider>
    </QueryClientProvider>,
  );
}

describe("AuthFlow integration", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    document.cookie = "roadguard_csrf=; expires=Thu, 01 Jan 1970 00:00:00 GMT; path=/";
  });

  it("redirects unauthenticated user to /login", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(
          JSON.stringify({
            error: { code: "NOT_AUTHENTICATED", message: "Oturum açın.", details: null },
          }),
          { status: 401, headers: { "Content-Type": "application/json" } },
        ),
      ),
    );

    renderWithRouter("/");

    await waitFor(() => {
      expect(screen.getByText("Kurumsal Oturum Açma")).toBeInTheDocument();
    });
  });

  it("shows API error on invalid credentials and navigates to Dashboard on valid login", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("/auth/me")) {
        return new Response(
          JSON.stringify({
            error: { code: "NOT_AUTHENTICATED", message: "Oturum yok.", details: null },
          }),
          { status: 401, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.endsWith("/auth/login") && init?.method === "POST") {
        const body = JSON.parse(String(init.body)) as { email: string; password: string };
        if (body.password === "wrong") {
          return new Response(
            JSON.stringify({
              error: {
                code: "INVALID_CREDENTIALS",
                message: "E-posta adresi veya parola hatalı.",
                details: null,
              },
            }),
            { status: 401, headers: { "Content-Type": "application/json" } },
          );
        }
        return new Response(JSON.stringify(ADMIN_USER), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.endsWith("/system/health")) {
        return new Response(JSON.stringify(HEALTH_PAYLOAD), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      throw new Error(`Unexpected fetch: ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    renderWithRouter("/");
    await waitFor(() => expect(screen.getByText("Kurumsal Oturum Açma")).toBeInTheDocument());

    fireEvent.change(screen.getByLabelText("E-posta Adresi"), {
      target: { value: "admin@roadguard.org" },
    });
    fireEvent.change(screen.getByLabelText("Parola"), {
      target: { value: "wrong" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Giriş Yap" }));

    await waitFor(() => {
      expect(screen.getByText("E-posta adresi veya parola hatalı.")).toBeInTheDocument();
    });

    fireEvent.change(screen.getByLabelText("Parola"), {
      target: { value: "AdminPass!123" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Giriş Yap" }));

    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "Genel Bakış" })).toBeInTheDocument();
    });
  });

  it("restores session via /auth/me on reload and logs out with CSRF header", async () => {
    document.cookie = "roadguard_csrf=csrf-reload-token; path=/";

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("/auth/me")) {
        return new Response(JSON.stringify(ADMIN_USER), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.endsWith("/system/health")) {
        return new Response(JSON.stringify(HEALTH_PAYLOAD), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.endsWith("/auth/logout") && init?.method === "POST") {
        return new Response(JSON.stringify({ message: "Oturum kapatıldı." }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      throw new Error(`Unexpected fetch: ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    renderWithRouter("/");

    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "Genel Bakış" })).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: "Çıkış Yap" }));

    await waitFor(() => {
      expect(screen.getByText("Kurumsal Oturum Açma")).toBeInTheDocument();
    });

    const logoutCall = fetchMock.mock.calls.find(([u]) => String(u).endsWith("/auth/logout"));
    expect(logoutCall?.[1]).toMatchObject({
      method: "POST",
      credentials: "include",
      headers: expect.objectContaining({ "X-CSRF-Token": "csrf-reload-token" }),
    });
  });

  it("blocks OPERATOR from ADMIN routes with 403 and allows ADMIN access", async () => {
    let activeUser = OPERATOR_USER;
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.endsWith("/auth/me")) {
          return new Response(JSON.stringify(activeUser), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          });
        }
        return new Response(JSON.stringify(HEALTH_PAYLOAD), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }),
    );

    const { unmount } = renderWithRouter("/users");
    await waitFor(() => {
      expect(screen.getByText("403 — Yetkisiz Erişim")).toBeInTheDocument();
    });
    unmount();

    activeUser = ADMIN_USER;
    renderWithRouter("/users");
    await waitFor(() => {
      expect(screen.getByText("Planlanan Aşama: A6 & A9")).toBeInTheDocument();
    });
  });
});

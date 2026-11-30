import { beforeEach, describe, expect, it, vi } from "vitest";

import { ApiError, getSystemHealth, login, logout, resolveApiBaseUrl } from "./apiClient";

describe("apiClient", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    document.cookie = "roadguard_csrf=; expires=Thu, 01 Jan 1970 00:00:00 GMT; path=/";
  });

  it("strips trailing slashes when resolving API base URL", () => {
    expect(resolveApiBaseUrl("http://localhost:8000/api/v1///")).toBe(
      "http://localhost:8000/api/v1",
    );
  });

  it("parses system health payload on HTTP 200", async () => {
    const sample = {
      status: "degraded",
      service: "roadguard-backend",
      version: "0.1.0",
      database: { status: "unreachable", detail: "OperationalError" },
      timestamp_utc: "2026-11-30T15:30:00+00:00",
    };

    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify(sample), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }),
    );
    vi.stubGlobal("fetch", fetchMock);

    const result = await getSystemHealth();
    expect(result).toEqual(sample);
    expect(fetchMock).toHaveBeenCalledWith(
      expect.stringMatching(/\/api\/v1\/system\/health$/),
      expect.objectContaining({ credentials: "include" }),
    );
  });

  it("throws structured ApiError when backend returns error envelope", async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(
        JSON.stringify({
          error: {
            code: "NOT_FOUND",
            message: "Kayıt bulunamadı.",
            details: null,
          },
        }),
        {
          status: 404,
          headers: { "Content-Type": "application/json" },
        },
      ),
    );
    vi.stubGlobal("fetch", fetchMock);

    await expect(getSystemHealth()).rejects.toMatchObject({
      name: "ApiError",
      status: 404,
      code: "NOT_FOUND",
      message: "Kayıt bulunamadı.",
    } satisfies Partial<ApiError>);
  });

  it("sends credentials on login and attaches X-CSRF-Token on unsafe requests", async () => {
    const user = {
      id: 1,
      name: "Sistem Yöneticisi",
      email: "admin@roadguard.org",
      role: "ADMIN",
      is_active: true,
      created_at: "2026-11-30T15:00:00Z",
    };

    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(
        new Response(JSON.stringify(user), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ message: "Oturum kapatıldı." }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      );
    vi.stubGlobal("fetch", fetchMock);

    const loggedIn = await login("admin@roadguard.org", "secret");
    expect(loggedIn.email).toBe("admin@roadguard.org");

    document.cookie = "roadguard_csrf=csrf-test-token-123; path=/";
    await logout();

    const logoutCall = fetchMock.mock.calls[1];
    expect(logoutCall[0]).toMatch(/\/api\/v1\/auth\/logout$/);
    expect(logoutCall[1]).toMatchObject({
      method: "POST",
      credentials: "include",
      headers: expect.objectContaining({
        "X-CSRF-Token": "csrf-test-token-123",
      }),
    });
  });
});

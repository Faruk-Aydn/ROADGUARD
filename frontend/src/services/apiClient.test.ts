import { beforeEach, describe, expect, it, vi } from "vitest";

import { ApiError, getSystemHealth, resolveApiBaseUrl } from "./apiClient";

describe("apiClient", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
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
});

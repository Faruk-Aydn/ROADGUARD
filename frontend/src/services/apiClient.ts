import type { UserPublic } from "../types/auth";

export interface ApiErrorPayload {
  error?: {
    code?: string;
    message?: string;
    details?: unknown;
  };
}

export class ApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly details: unknown;

  constructor(status: number, code: string, message: string, details: unknown = null) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.details = details;
  }
}

export interface SystemHealthResponse {
  status: "ok" | "degraded";
  service: string;
  version: string;
  database: {
    status: "connected" | "unreachable";
    detail: string | null;
  };
  timestamp_utc: string;
}

const DEFAULT_API_BASE_URL = "/api/v1";
const CSRF_COOKIE_NAME = "roadguard_csrf";
const CSRF_HEADER_NAME = "X-CSRF-Token";
const UNSAFE_METHODS = new Set(["POST", "PUT", "PATCH", "DELETE"]);

export function resolveApiBaseUrl(envUrl?: string): string {
  const raw = (envUrl ?? import.meta.env.VITE_API_BASE_URL ?? DEFAULT_API_BASE_URL).trim();
  return raw.replace(/\/+$/, "");
}

/**
 * Reads a readable (non-httpOnly) cookie by name.
 * Used exclusively to echo the double-submit CSRF token header on unsafe requests.
 */
export function readCookie(name: string): string | null {
  if (typeof document === "undefined" || !document.cookie) {
    return null;
  }
  const prefix = `${encodeURIComponent(name)}=`;
  for (const part of document.cookie.split(";")) {
    const trimmed = part.trim();
    if (trimmed.startsWith(prefix)) {
      return decodeURIComponent(trimmed.slice(prefix.length));
    }
  }
  return null;
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const baseUrl = resolveApiBaseUrl();
  const normalizedPath = path.startsWith("/") ? path : `/${path}`;
  const url = `${baseUrl}${normalizedPath}`;
  const method = (init?.method ?? "GET").toUpperCase();
  const csrfToken = UNSAFE_METHODS.has(method) ? readCookie(CSRF_COOKIE_NAME) : null;

  let response: Response;
  try {
    response = await fetch(url, {
      credentials: "include",
      ...init,
      headers: {
        Accept: "application/json",
        ...(init?.body ? { "Content-Type": "application/json" } : {}),
        ...(csrfToken ? { [CSRF_HEADER_NAME]: csrfToken } : {}),
        ...init?.headers,
      },
    });
  } catch (err) {
    throw new ApiError(
      0,
      "NETWORK_ERROR",
      "Sunucuya ulaşılamadı. Backend servisinin çalıştığından emin olun.",
      err instanceof Error ? err.message : null,
    );
  }

  let body: unknown = null;
  const contentType = response.headers.get("content-type") ?? "";
  if (contentType.includes("application/json")) {
    body = await response.json();
  }

  if (!response.ok) {
    const payload = (body ?? {}) as ApiErrorPayload;
    throw new ApiError(
      response.status,
      payload.error?.code ?? `HTTP_${response.status}`,
      payload.error?.message ?? "İstek başarısız oldu.",
      payload.error?.details ?? null,
    );
  }

  return body as T;
}

export function getSystemHealth(): Promise<SystemHealthResponse> {
  return requestJson<SystemHealthResponse>("/system/health");
}

export function login(email: string, password: string): Promise<UserPublic> {
  return requestJson<UserPublic>("/auth/login", {
    method: "POST",
    body: JSON.stringify({ email, password }),
  });
}

export function logout(): Promise<{ message: string }> {
  return requestJson<{ message: string }>("/auth/logout", {
    method: "POST",
  });
}

export function getMe(): Promise<UserPublic> {
  return requestJson<UserPublic>("/auth/me");
}

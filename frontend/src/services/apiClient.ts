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

const DEFAULT_API_BASE_URL = "http://localhost:8000/api/v1";

export function resolveApiBaseUrl(envUrl?: string): string {
  const raw = (envUrl ?? import.meta.env.VITE_API_BASE_URL ?? DEFAULT_API_BASE_URL).trim();
  return raw.replace(/\/+$/, "");
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const baseUrl = resolveApiBaseUrl();
  const normalizedPath = path.startsWith("/") ? path : `/${path}`;
  const url = `${baseUrl}${normalizedPath}`;

  let response: Response;
  try {
    response = await fetch(url, {
      credentials: "include",
      ...init,
      headers: {
        Accept: "application/json",
        ...(init?.body ? { "Content-Type": "application/json" } : {}),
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

import type {
  AnalysisCreateResponse,
  AnalysisListResponse,
  AnalysisResultsResponse,
  AnalysisSessionItem,
  AnalysisSourceType,
  AnalysisStatusValue,
  DetectionDetailResponse,
  NearbyDetectionsResponse,
  WorkOrder,
  WorkOrderFilter,
  WorkOrderInput,
  WorkOrderListResponse,
  EvidenceVariant,
  StatusHistoryItem,
} from "../types/analysis";
import type { UserPublic } from "../types/auth";
import type { DetectionStatusValue } from "../components/ui/Badge";
import type {
  DashboardSummary,
  DetectionFilterParams,
  DetectionListParams,
  DetectionListResponse,
  MapIncidentsResponse,
  TrendBucket,
  TrendsResponse,
} from "../types/detections";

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

export interface WorkerHealthResponse {
  status: "online" | "stale" | "offline";
  active: boolean;
  last_heartbeat_utc: string | null;
  last_completed_at_utc: string | null;
  queued_jobs: number;
  processing_jobs: number;
}

export interface SystemHealthResponse {
  status: "ok" | "degraded";
  service: string;
  version: string;
  database: {
    status: "connected" | "unreachable";
    detail: string | null;
  };
  worker?: WorkerHealthResponse | null;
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
  const isFormData = typeof FormData !== "undefined" && init?.body instanceof FormData;
  const csrfToken = UNSAFE_METHODS.has(method) ? readCookie(CSRF_COOKIE_NAME) : null;

  let response: Response;
  try {
    response = await fetch(url, {
      credentials: "include",
      ...init,
      headers: {
        Accept: "application/json",
        ...(init?.body && !isFormData ? { "Content-Type": "application/json" } : {}),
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

export interface CreateAnalysisParams {
  file: File;
  sourceType: "IMAGE" | "VIDEO" | "DEMO";
  confidenceThreshold?: number;
  latitude?: number;
  longitude?: number;
  gpsTrack?: File | null;
  videoStartedAt?: string;
  realtimeReplay?: boolean;
}

export function createAnalysis({
  file,
  sourceType,
  confidenceThreshold = 0.35,
  latitude,
  longitude,
  gpsTrack,
  videoStartedAt,
  realtimeReplay,
}: CreateAnalysisParams): Promise<AnalysisCreateResponse> {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("source_type", sourceType);
  formData.append("confidence_threshold", String(confidenceThreshold));
  if (latitude !== undefined && longitude !== undefined) {
    formData.append("latitude", String(latitude));
    formData.append("longitude", String(longitude));
  }
  if (realtimeReplay) formData.append("realtime_replay", "true");
  if (gpsTrack) {
    formData.append("gps_track", gpsTrack);
    if (videoStartedAt) formData.append("video_started_at", new Date(videoStartedAt).toISOString());
  }
  return requestJson<AnalysisCreateResponse>("/analyses", {
    method: "POST",
    body: formData,
  });
}

export interface ListAnalysesParams {
  status?: AnalysisStatusValue | "";
  sourceType?: AnalysisSourceType | "";
  limit?: number;
  offset?: number;
}

export function listAnalyses(params: ListAnalysesParams = {}): Promise<AnalysisListResponse> {
  const query = new URLSearchParams();
  if (params.status) query.set("status", params.status);
  if (params.sourceType) query.set("source_type", params.sourceType);
  if (params.limit !== undefined) query.set("limit", String(params.limit));
  if (params.offset !== undefined) query.set("offset", String(params.offset));
  const suffix = query.toString() ? `?${query.toString()}` : "";
  return requestJson<AnalysisListResponse>(`/analyses${suffix}`);
}

export function getAnalysis(sessionId: number | string): Promise<AnalysisSessionItem> {
  return requestJson<AnalysisSessionItem>(`/analyses/${sessionId}`);
}

export function cancelAnalysis(sessionId: number | string): Promise<AnalysisSessionItem> {
  return requestJson<AnalysisSessionItem>(`/analyses/${sessionId}/cancel`, {
    method: "POST",
  });
}

export function getAnalysisResults(
  sessionId: number | string,
  params: { limit?: number; offset?: number } = {},
): Promise<AnalysisResultsResponse> {
  const query = new URLSearchParams();
  if (params.limit !== undefined) query.set("limit", String(params.limit));
  if (params.offset !== undefined) query.set("offset", String(params.offset));
  const suffix = query.toString() ? `?${query.toString()}` : "";
  return requestJson<AnalysisResultsResponse>(`/analyses/${sessionId}/results${suffix}`);
}

export function getDetectionDetail(detectionId: number | string): Promise<DetectionDetailResponse> {
  return requestJson<DetectionDetailResponse>(`/detections/${detectionId}`);
}

export function getNearbyDetections(detectionId: number | string): Promise<NearbyDetectionsResponse> {
  return requestJson<NearbyDetectionsResponse>(`/detections/${detectionId}/nearby`);
}

export function getWorkOrder(detectionId: number | string): Promise<WorkOrder | null> {
  return requestJson<WorkOrder | null>(`/detections/${detectionId}/work-order`);
}

export function saveWorkOrder(detectionId: number | string, input: WorkOrderInput): Promise<WorkOrder> {
  return requestJson<WorkOrder>(`/detections/${detectionId}/work-order`, {
    method: "PUT",
    body: JSON.stringify(input),
  });
}

export function listWorkOrders(status: WorkOrderFilter): Promise<WorkOrderListResponse> {
  return requestJson<WorkOrderListResponse>(`/maintenance/work-orders?status=${status}`);
}

export function buildEvidenceUrl(evidenceId: number, variant: EvidenceVariant): string {
  return `${resolveApiBaseUrl()}/evidence/${evidenceId}/${variant}`;
}

// ---------------------------------------------------------------------------
// Detection management, dashboard, reports and map (A7)
// ---------------------------------------------------------------------------

export function buildQueryString(params: object): string {
  const query = new URLSearchParams();
  for (const [key, value] of Object.entries(params as Record<string, unknown>)) {
    if (value === undefined || value === null || value === "") continue;
    query.set(key, String(value));
  }
  const text = query.toString();
  return text ? `?${text}` : "";
}

export function listDetections(params: DetectionListParams = {}): Promise<DetectionListResponse> {
  return requestJson<DetectionListResponse>(`/detections${buildQueryString(params)}`);
}

export function buildDetectionsExportUrl(filters: DetectionFilterParams = {}): string {
  return `${resolveApiBaseUrl()}/detections/export${buildQueryString(filters)}`;
}

/** Turkish A4 PDF (summary, top evidence, list) over the same filters as the CSV export. */
export function buildDetectionsPdfUrl(filters: DetectionFilterParams = {}): string {
  return `${resolveApiBaseUrl()}/reports/detections.pdf${buildQueryString(filters)}`;
}

export function updateDetectionStatus(
  detectionId: number | string,
  status: DetectionStatusValue,
  description?: string,
): Promise<DetectionDetailResponse> {
  return requestJson<DetectionDetailResponse>(`/detections/${detectionId}/status`, {
    method: "PATCH",
    body: JSON.stringify({ status, description: description?.trim() || null }),
  });
}

export function addDetectionNote(
  detectionId: number | string,
  description: string,
): Promise<StatusHistoryItem> {
  return requestJson<StatusHistoryItem>(`/detections/${detectionId}/notes`, {
    method: "POST",
    body: JSON.stringify({ description }),
  });
}

export function getDashboardSummary(filters: DetectionFilterParams = {}): Promise<DashboardSummary> {
  return requestJson<DashboardSummary>(`/dashboard/summary${buildQueryString(filters)}`);
}

export function getDashboardTrends(
  filters: DetectionFilterParams = {},
  bucket: TrendBucket = "day",
): Promise<TrendsResponse> {
  return requestJson<TrendsResponse>(`/dashboard/trends${buildQueryString({ ...filters, bucket })}`);
}

export function getMapIncidents(filters: DetectionFilterParams = {}): Promise<MapIncidentsResponse> {
  return requestJson<MapIncidentsResponse>(`/map/incidents${buildQueryString(filters)}`);
}

export interface ModelInfoResponse {
  model_id: string | null;
  weights_file: string;
  weights_present: boolean;
  weights_sha256: string | null;
  expected_sha256: string | null;
  sha256_verified: boolean;
  weights_size_bytes: number | null;
  classes: { raw_class_name: string; damage_type: string; rdd_code: string | null }[];
  default_confidence_threshold: number;
  device_preference: string;
  worker_device: string | null;
  worker_state: string | null;
  measured_sessions: number;
  avg_fps: number | null;
  avg_latency_ms: number | null;
  recent_errors: { id: number; component: string; level: string; message: string; created_at: string }[];
  fusion_members: {
    name: string;
    weights_file: string;
    weights_present: boolean;
    sha256_verified: boolean;
    use_classes: string[];
    min_confidence: number | null;
    tta: boolean;
    single_frame_only: boolean;
  }[];
  surface_gate: {
    weights_file: string;
    weights_present: boolean;
    sha256_verified: boolean;
    gated_surfaces: string[];
    suppress_classes: string[];
    every_n_frames: number;
    window: number;
    min_probability: number;
  } | null;
}

export interface GpsStatusResponse {
  configured: boolean;
  last_fix: {
    recorded_at: string;
    latitude: number;
    longitude: number;
    accuracy_m: number | null;
    speed_mps: number | null;
  } | null;
  age_s: number | null;
  fixes_last_minute: number;
}

export function getGpsStatus(): Promise<GpsStatusResponse> {
  return requestJson<GpsStatusResponse>("/gps/status");
}

export interface RecordingPart {
  name: string;
  size_bytes: number;
}

export interface RecordingListResponse {
  session_id: number;
  parts: RecordingPart[];
}

export function getRecordings(sessionId: number): Promise<RecordingListResponse> {
  return requestJson<RecordingListResponse>(`/analyses/${sessionId}/recordings`);
}

export function buildRecordingUrl(sessionId: number, name: string): string {
  return `${resolveApiBaseUrl()}/analyses/${sessionId}/recordings/${encodeURIComponent(name)}`;
}

export function getModelInfo(): Promise<ModelInfoResponse> {
  return requestJson<ModelInfoResponse>("/system/model");
}

// ---------------------------------------------------------------------------
// Live camera / stream (A9)
// ---------------------------------------------------------------------------

export interface LiveRecentEvent {
  event_key: string;
  damage_type: string;
  raw_class_name: string;
  confidence: number;
  detected_at_utc: string;
}

export interface LiveStatusResponse {
  session: AnalysisSessionItem;
  streaming: boolean;
  frame_index: number | null;
  fps: number | null;
  inference_ms: number | null;
  total_ms: number | null;
  detections_in_frame: number;
  events_total: number;
  events_by_class: Record<string, number>;
  recent_events: LiveRecentEvent[];
  paused: boolean;
  updated_at_utc: string | null;
}

export interface StartLiveParams {
  cameraIndex: number;
  /** Phone IP camera (in-vehicle); overrides cameraIndex when set. */
  streamUrl?: string | null;
  confidenceThreshold: number;
  latitude?: number;
  longitude?: number;
}

export function startLiveSession(params: StartLiveParams): Promise<AnalysisSessionItem> {
  return requestJson<AnalysisSessionItem>("/analyses/live", {
    method: "POST",
    body: JSON.stringify({
      camera_index: params.cameraIndex,
      stream_url: params.streamUrl || null,
      confidence_threshold: params.confidenceThreshold,
      latitude: params.latitude ?? null,
      longitude: params.longitude ?? null,
    }),
  });
}

export function pauseAnalysis(sessionId: number | string): Promise<AnalysisSessionItem> {
  return requestJson<AnalysisSessionItem>(`/analyses/${sessionId}/pause`, { method: "POST" });
}

export function resumeAnalysis(sessionId: number | string): Promise<AnalysisSessionItem> {
  return requestJson<AnalysisSessionItem>(`/analyses/${sessionId}/resume`, { method: "POST" });
}

export function getLiveStatus(sessionId: number | string): Promise<LiveStatusResponse> {
  return requestJson<LiveStatusResponse>(`/analyses/${sessionId}/live`);
}

export function buildStreamUrl(sessionId: number | string, attempt = 0): string {
  return `${resolveApiBaseUrl()}/analyses/${sessionId}/stream.mjpg?a=${attempt}`;
}

// ---------------------------------------------------------------------------
// User management (ADMIN)
// ---------------------------------------------------------------------------

export interface UserCreatePayload {
  name: string;
  email: string;
  password: string;
  role: UserPublic["role"];
}

export function listUsers(): Promise<UserPublic[]> {
  return requestJson<UserPublic[]>("/users");
}

export function createUser(payload: UserCreatePayload): Promise<UserPublic> {
  return requestJson<UserPublic>("/users", { method: "POST", body: JSON.stringify(payload) });
}

export function updateUser(
  userId: number,
  payload: Partial<Pick<UserPublic, "name" | "role" | "is_active">>,
): Promise<UserPublic> {
  return requestJson<UserPublic>(`/users/${userId}`, { method: "PATCH", body: JSON.stringify(payload) });
}

export function resetUserPassword(userId: number, password: string): Promise<UserPublic> {
  return requestJson<UserPublic>(`/users/${userId}/password`, {
    method: "POST",
    body: JSON.stringify({ password }),
  });
}

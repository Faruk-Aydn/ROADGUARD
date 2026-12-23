import type { PriorityLevelValue } from "../components/ui/Badge";

export type AnalysisSourceType = "IMAGE" | "VIDEO" | "DEMO" | "CAMERA";

export type AnalysisStatusValue =
  | "PENDING"
  | "QUEUED"
  | "PROCESSING"
  | "RUNNING"
  | "PAUSED"
  | "STOPPED"
  | "COMPLETED"
  | "FAILED"
  | "CANCELLED";

export const TERMINAL_ANALYSIS_STATUSES: ReadonlySet<AnalysisStatusValue> = new Set([
  "COMPLETED",
  "FAILED",
  "CANCELLED",
  "STOPPED",
]);

export function isTerminalAnalysisStatus(status?: AnalysisStatusValue | null): boolean {
  return Boolean(status && TERMINAL_ANALYSIS_STATUSES.has(status));
}

export interface AnalysisCreateResponse {
  session_id: number;
  source_type: AnalysisSourceType;
  source_name: string;
  status: AnalysisStatusValue;
  confidence_threshold: number;
  total_frames: number | null;
  created_at: string;
}

export interface AnalysisSessionItem {
  id: number;
  source_type: AnalysisSourceType;
  source_name: string;
  status: AnalysisStatusValue;
  confidence_threshold: number;
  frames_processed: number;
  total_frames: number | null;
  progress_percent: number | null;
  avg_fps: number | null;
  avg_latency_ms: number | null;
  detection_count: number;
  cancellable: boolean;
  cancel_requested: boolean;
  pause_requested?: boolean;
  realtime_replay?: boolean;
  latitude?: number | null;
  longitude?: number | null;
  location_source?: string | null;
  error_message: string | null;
  created_at: string;
  started_at: string | null;
  ended_at: string | null;
}

export interface AnalysisListResponse {
  items: AnalysisSessionItem[];
  total: number;
  limit: number;
  offset: number;
}

export interface DetectionBBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface EvidenceLinks {
  id: number;
  original_url: string;
  annotated_url: string;
  thumbnail_url: string;
}

export type EvidenceVariant = "original" | "annotated" | "thumbnail";

export interface StatusHistoryItem {
  id: number;
  entry_type: "STATUS_CHANGE" | "REVIEW_NOTE";
  old_status: string | null;
  new_status: string;
  changed_by: number | null;
  description: string | null;
  changed_at: string;
}

export interface DetectionListItem {
  id: number;
  event_key: string;
  session_id: number | null;
  track_id: number | null;
  damage_type: "POTHOLE" | "CRACK";
  raw_class_name: string;
  confidence: number;
  priority_score: number;
  priority_level: PriorityLevelValue;
  bbox: DetectionBBox;
  frame_width: number;
  frame_height: number;
  video_position_ms: number | null;
  detected_at: string;
  source_type: AnalysisSourceType;
  source_name: string;
  status: "PENDING" | "PLANNED" | "COMPLETED" | "INVALID";
  evidence: EvidenceLinks | null;
  latest_history: StatusHistoryItem | null;
  latitude?: number | null;
  longitude?: number | null;
}

export interface AnalysisResultsResponse {
  session: AnalysisSessionItem;
  items: DetectionListItem[];
  total: number;
  limit: number;
  offset: number;
  by_damage_type: Record<string, number>;
  by_priority_level: Record<string, number>;
}

export interface DetectionDetailResponse extends DetectionListItem {
  priority_breakdown: Record<string, unknown>;
  session: AnalysisSessionItem | null;
  status_history: StatusHistoryItem[];
}

export interface NearbyDetectionItem extends DetectionListItem {
  distance_m: number;
}

export interface NearbyDetectionsResponse {
  radius_m: number;
  items: NearbyDetectionItem[];
}

export interface WorkOrder {
  id: number;
  detection_id: number;
  status: string;
  team: string | null;
  planned_date: string | null;
  estimated_cost: number | null;
  actual_cost: number | null;
  description: string | null;
  created_by_name: string | null;
  created_at: string;
  updated_at: string;
  completed_at: string | null;
  overdue: boolean;
}

export interface WorkOrderInput {
  team: string | null;
  planned_date: string | null;
  estimated_cost: number | null;
  actual_cost: number | null;
  description: string | null;
}

export interface WorkOrderListItem extends WorkOrder {
  raw_class_name: string;
  damage_type: string;
  priority_level: string;
  priority_score: number;
  detected_at: string;
  source_name: string;
  source_type: string;
}

export interface WorkOrderListResponse {
  items: WorkOrderListItem[];
  summary: {
    total: number;
    open: number;
    overdue: number;
    completed: number;
    estimated_cost_open: number;
    actual_cost_completed: number;
  };
}

export type WorkOrderFilter = "open" | "overdue" | "completed" | "all";

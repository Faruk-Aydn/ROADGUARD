import type { DetectionStatusValue, PriorityLevelValue } from "../components/ui/Badge";
import type { DetectionListItem } from "./analysis";

export type DamageTypeValue = "POTHOLE" | "CRACK";

export interface DetectionFilterParams {
  damage_type?: DamageTypeValue | "";
  priority_level?: PriorityLevelValue | "";
  status?: DetectionStatusValue | "";
  date_from?: string;
  date_to?: string;
  min_confidence?: number | null;
  has_gps?: boolean | null;
  q?: string;
}

export interface DetectionListParams extends DetectionFilterParams {
  sort_by?: "detected_at" | "priority_score" | "confidence" | "id";
  sort_dir?: "asc" | "desc";
  limit?: number;
  offset?: number;
}

export interface DetectionListResponse {
  items: DetectionListItem[];
  total: number;
  limit: number;
  offset: number;
}

export interface DashboardSummary {
  total: number;
  critical_open: number;
  by_status: Record<string, number>;
  by_damage_type: Record<string, number>;
  by_priority_level: Record<string, number>;
  completion_rate: number | null;
  with_gps: number;
  without_gps: number;
  avg_confidence: number | null;
  demo_count: number;
  recent: DetectionListItem[];
  critical: DetectionListItem[];
}

export type TrendBucket = "day" | "week" | "month";

export interface TrendPoint {
  bucket_start: string;
  total: number;
  by_damage_type: Record<string, number>;
}

export interface TrendsResponse {
  bucket: TrendBucket;
  timezone: string;
  points: TrendPoint[];
}

export interface MapIncident {
  id: number;
  latitude: number;
  longitude: number;
  damage_type: DamageTypeValue;
  priority_level: PriorityLevelValue;
  priority_score: number;
  status: DetectionStatusValue;
  confidence: number;
  detected_at: string;
  thumbnail_url: string | null;
}

export interface MapIncidentsResponse {
  items: MapIncident[];
  total_with_gps: number;
  total_without_gps: number;
  truncated: boolean;
}

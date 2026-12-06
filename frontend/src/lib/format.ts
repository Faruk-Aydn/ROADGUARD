import type { DetectionStatusValue, PriorityLevelValue } from "../components/ui/Badge";

export const DISPLAY_TIMEZONE = "Europe/Istanbul";

const dateTimeFormatter = new Intl.DateTimeFormat("tr-TR", {
  timeZone: DISPLAY_TIMEZONE,
  dateStyle: "short",
  timeStyle: "short",
});

const dateFormatter = new Intl.DateTimeFormat("tr-TR", {
  timeZone: DISPLAY_TIMEZONE,
  day: "2-digit",
  month: "short",
});

/** Format a UTC ISO timestamp in Turkey local time. */
export function formatDateTime(iso: string | null | undefined): string {
  if (!iso) return "—";
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? "—" : dateTimeFormatter.format(date);
}

/** Format a YYYY-MM-DD bucket key (already local) as a short Turkish date. */
export function formatBucketDate(key: string): string {
  const date = new Date(`${key}T12:00:00Z`);
  return Number.isNaN(date.getTime()) ? key : dateFormatter.format(date);
}

export function formatPercent(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined) return "—";
  return `%${(value * 100).toFixed(digits)}`;
}

export function formatCoordinate(lat?: number | null, lon?: number | null): string {
  if (lat === null || lat === undefined || lon === null || lon === undefined) return "GPS yok";
  return `${lat.toFixed(5)}, ${lon.toFixed(5)}`;
}

export const DAMAGE_TYPE_LABELS: Record<string, string> = {
  POTHOLE: "Çukur",
  CRACK: "Çatlak",
};

export const RAW_CLASS_LABELS: Record<string, string> = {
  pothole: "Çukur",
  longitudinal_crack: "Boyuna çatlak",
  transverse_crack: "Enine çatlak",
  alligator_crack: "Timsah sırtı çatlak",
};

export const STATUS_LABELS: Record<DetectionStatusValue, string> = {
  PENDING: "İncelenecek",
  PLANNED: "Bakım Planlandı",
  COMPLETED: "Tamamlandı",
  INVALID: "Geçersiz",
};

export const PRIORITY_LABELS: Record<PriorityLevelValue, string> = {
  CRITICAL: "Kritik",
  HIGH: "Yüksek",
  MEDIUM: "Orta",
  LOW: "Düşük",
};

export const SOURCE_LABELS: Record<string, string> = {
  IMAGE: "Görsel",
  VIDEO: "Video",
  CAMERA: "Kamera",
  DEMO: "DEMO",
};

export const PRIORITY_COLORS: Record<PriorityLevelValue, string> = {
  CRITICAL: "#DC2626",
  HIGH: "#EA580C",
  MEDIUM: "#D97706",
  LOW: "#16A34A",
};

export const STATUS_COLORS: Record<DetectionStatusValue, string> = {
  PENDING: "#2563EB",
  PLANNED: "#7C3AED",
  COMPLETED: "#16A34A",
  INVALID: "#64748B",
};

export const DAMAGE_TYPE_COLORS: Record<string, string> = {
  POTHOLE: "#DC2626",
  CRACK: "#2563EB",
};

/** Convert a local `YYYY-MM-DD` date input into an ISO UTC bound for the API. */
export function dateInputToIso(value: string, endOfDay: boolean): string | undefined {
  if (!value) return undefined;
  // Turkey has a fixed UTC+03:00 offset (no DST since 2016).
  return new Date(`${value}T${endOfDay ? "23:59:59.999" : "00:00:00.000"}+03:00`).toISOString();
}

const TRY_FORMAT = new Intl.NumberFormat("tr-TR", { style: "currency", currency: "TRY", maximumFractionDigits: 2 });

export function formatTry(value: number | null | undefined): string {
  return value == null ? "—" : TRY_FORMAT.format(value);
}

/** "2026-12-06" -> "06.12.2026" (calendar date, no timezone shift). */
export function formatPlainDate(value: string | null | undefined): string {
  if (!value) return "—";
  const [y, m, d] = value.split("-");
  return `${d}.${m}.${y}`;
}

import type { UserRole } from "../../types/auth";

export type DetectionStatusValue = "PENDING" | "PLANNED" | "COMPLETED" | "INVALID";
export type PriorityLevelValue = "CRITICAL" | "HIGH" | "MEDIUM" | "LOW";

const STATUS_META: Record<DetectionStatusValue, { label: string; style: string }> = {
  PENDING: {
    label: "İncelenecek",
    style: "border-blue-200 bg-blue-50 text-[#2563EB]",
  },
  PLANNED: {
    label: "Bakım Planlandı",
    style: "border-violet-200 bg-violet-50 text-[#7C3AED]",
  },
  COMPLETED: {
    label: "Tamamlandı",
    style: "border-green-200 bg-green-50 text-[#16A34A]",
  },
  INVALID: {
    label: "Geçersiz",
    style: "border-slate-200 bg-slate-100 text-[#64748B]",
  },
};

const PRIORITY_META: Record<PriorityLevelValue, { label: string; style: string }> = {
  CRITICAL: {
    label: "Kritik",
    style: "border-red-200 bg-red-50 text-[#DC2626]",
  },
  HIGH: {
    label: "Yüksek",
    style: "border-orange-200 bg-orange-50 text-[#EA580C]",
  },
  MEDIUM: {
    label: "Orta",
    style: "border-amber-200 bg-amber-50 text-[#D97706]",
  },
  LOW: {
    label: "Düşük",
    style: "border-green-200 bg-green-50 text-[#16A34A]",
  },
};

const ROLE_META: Record<UserRole, { label: string; style: string }> = {
  ADMIN: {
    label: "Sistem Yöneticisi",
    style: "border-blue-200 bg-[#EFF6FF] text-[#2563EB]",
  },
  OPERATOR: {
    label: "Saha Operatörü",
    style: "border-teal-200 bg-teal-50 text-[#0D9488]",
  },
};

export function StatusBadge({ status }: { status: DetectionStatusValue }) {
  const meta = STATUS_META[status];
  return (
    <span
      className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-xs font-medium ${meta.style}`}
    >
      {meta.label}
    </span>
  );
}

export function PriorityBadge({ priority }: { priority: PriorityLevelValue }) {
  const meta = PRIORITY_META[priority];
  return (
    <span
      className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-xs font-medium ${meta.style}`}
    >
      {meta.label}
    </span>
  );
}

export function RoleBadge({ role }: { role: UserRole }) {
  const meta = ROLE_META[role];
  return (
    <span
      className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-xs font-medium ${meta.style}`}
    >
      {meta.label}
    </span>
  );
}

/** Marks sample/presentation data so it is never mistaken for real field detections. */
export function ReplayBadge() {
  return (
    <span
      title="Kayıtlı video, çekildiği hızda canlı kamera gibi oynatıldı"
      className="inline-flex items-center rounded border border-violet-300 bg-violet-100 px-1.5 py-0.5 text-[10px] font-bold tracking-wide text-violet-800"
    >
      KAYIT TEKRARI
    </span>
  );
}

export function DemoBadge() {
  return (
    <span
      title="Örnek/sunum verisi"
      className="inline-flex items-center rounded border border-amber-300 bg-amber-100 px-1.5 py-0.5 text-[10px] font-bold tracking-wide text-amber-800"
    >
      DEMO
    </span>
  );
}

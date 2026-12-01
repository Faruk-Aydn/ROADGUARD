import type { AnalysisStatusValue } from "../../types/analysis";

const ANALYSIS_STATUS_META: Record<AnalysisStatusValue, { label: string; style: string }> = {
  PENDING: {
    label: "Hazırlanıyor",
    style: "border-slate-200 bg-slate-100 text-slate-700",
  },
  QUEUED: {
    label: "Kuyrukta",
    style: "border-blue-200 bg-blue-50 text-[#2563EB]",
  },
  PROCESSING: {
    label: "İşleniyor",
    style: "border-indigo-200 bg-indigo-50 text-indigo-700",
  },
  RUNNING: {
    label: "Çalışıyor",
    style: "border-indigo-200 bg-indigo-50 text-indigo-700",
  },
  PAUSED: {
    label: "Duraklatıldı",
    style: "border-amber-200 bg-amber-50 text-[#D97706]",
  },
  STOPPED: {
    label: "Durduruldu",
    style: "border-slate-200 bg-slate-100 text-slate-600",
  },
  COMPLETED: {
    label: "Tamamlandı",
    style: "border-green-200 bg-green-50 text-[#16A34A]",
  },
  FAILED: {
    label: "Başarısız",
    style: "border-red-200 bg-red-50 text-[#DC2626]",
  },
  CANCELLED: {
    label: "İptal Edildi",
    style: "border-slate-300 bg-slate-100 text-slate-600",
  },
};

export function AnalysisStatusBadge({ status }: { status: AnalysisStatusValue }) {
  const meta = ANALYSIS_STATUS_META[status] ?? {
    label: status,
    style: "border-slate-200 bg-slate-100 text-slate-700",
  };
  return (
    <span
      className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-xs font-medium ${meta.style}`}
    >
      {meta.label}
    </span>
  );
}

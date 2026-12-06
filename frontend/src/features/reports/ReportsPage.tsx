import { useQuery } from "@tanstack/react-query";
import { CheckCircle2, Download, FileText, Layers, MapPin, Target } from "lucide-react";
import { useState } from "react";

import {
  DistributionBars,
  TrendChart,
} from "../../components/data/Charts";
import { StatCard } from "../../components/data/StatCard";
import { toDistribution } from "../../lib/chartData";
import { FilterBar } from "../../components/data/FilterBar";
import { ErrorState } from "../../components/feedback/ErrorState";
import { LoadingState } from "../../components/feedback/LoadingState";
import { Card, CardDescription, CardHeader, CardTitle } from "../../components/ui/Card";
import { useDetectionFilters } from "../../hooks/useDetectionFilters";
import {
  DAMAGE_TYPE_COLORS,
  DAMAGE_TYPE_LABELS,
  PRIORITY_COLORS,
  PRIORITY_LABELS,
  STATUS_COLORS,
  STATUS_LABELS,
  formatPercent,
} from "../../lib/format";
import {
  buildDetectionsExportUrl,
  buildDetectionsPdfUrl,
  getDashboardSummary,
  getDashboardTrends,
} from "../../services/apiClient";
import type { TrendBucket } from "../../types/detections";

const BUCKET_LABELS: Record<TrendBucket, string> = { day: "Günlük", week: "Haftalık", month: "Aylık" };

export function ReportsPage() {
  const { filters, setFilters, apiFilters } = useDetectionFilters();
  const [bucket, setBucket] = useState<TrendBucket>("week");

  const summaryQuery = useQuery({
    queryKey: ["dashboard", "summary", "report", apiFilters],
    queryFn: () => getDashboardSummary(apiFilters),
    retry: false,
  });
  const trendsQuery = useQuery({
    queryKey: ["dashboard", "trends", "report", apiFilters, bucket],
    queryFn: () => getDashboardTrends(apiFilters, bucket),
    retry: false,
  });

  const s = summaryQuery.data;

  return (
    <div className="space-y-6">
      <Card>
        <CardHeader>
          <div>
            <CardTitle>Raporlama</CardTitle>
            <CardDescription>Seçili filtrelerle hesaplanan istatistikler; PDF rapor ve CSV dışa aktarma</CardDescription>
          </div>
          <div className="flex flex-wrap gap-2">
            <a
              href={buildDetectionsPdfUrl(apiFilters)}
              download
              className="inline-flex h-8 items-center gap-1.5 rounded-lg bg-[var(--rg-blue)] px-3 text-xs font-medium text-white hover:bg-blue-700"
            >
              <FileText className="h-3.5 w-3.5" aria-hidden="true" />
              PDF Rapor
            </a>
            <a
              href={buildDetectionsExportUrl(apiFilters)}
              download
              className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-[var(--rg-border)] bg-white px-3 text-xs font-medium text-[var(--rg-text-primary)] hover:bg-slate-50"
            >
              <Download className="h-3.5 w-3.5" aria-hidden="true" />
              CSV Dışa Aktar
            </a>
          </div>
        </CardHeader>
        <FilterBar
          value={filters}
          onChange={setFilters}
          fields={["damage_type", "priority_level", "status", "date_from", "date_to", "min_confidence"]}
        />
      </Card>

      {summaryQuery.isLoading && <LoadingState message="Rapor hesaplanıyor..." />}
      {summaryQuery.isError && (
        <ErrorState title="Rapor alınamadı" message={summaryQuery.error.message} onRetry={() => void summaryQuery.refetch()} />
      )}

      {s && (
        <>
          <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <StatCard label="Toplam tespit" value={s.total} icon={Layers} />
            <StatCard
              label="Bakım tamamlanma oranı"
              value={formatPercent(s.completion_rate)}
              icon={CheckCircle2}
              accent="#16A34A"
              hint="Geçersiz tespitler hariç"
            />
            <StatCard label="Ortalama model güveni" value={formatPercent(s.avg_confidence)} icon={Target} accent="#0D9488" />
            <StatCard
              label="Konum verisi olan"
              value={s.with_gps}
              icon={MapPin}
              accent="#7C3AED"
              hint={`${s.without_gps} kayıtta GPS yok`}
            />
          </div>

          <Card>
            <CardHeader>
              <div>
                <CardTitle>Zamana Göre Tespit</CardTitle>
                <CardDescription>{BUCKET_LABELS[bucket]} gruplama, Türkiye saati</CardDescription>
              </div>
              <div className="flex gap-1.5" role="group" aria-label="Zaman gruplaması">
                {(Object.keys(BUCKET_LABELS) as TrendBucket[]).map((b) => (
                  <button
                    key={b}
                    type="button"
                    aria-pressed={bucket === b}
                    onClick={() => setBucket(b)}
                    className={[
                      "h-8 rounded-lg border px-3 text-xs font-medium",
                      bucket === b
                        ? "border-[var(--rg-blue)] bg-[var(--rg-blue-light)] text-[var(--rg-blue)]"
                        : "border-[var(--rg-border)] bg-white text-[var(--rg-text-secondary)]",
                    ].join(" ")}
                  >
                    {BUCKET_LABELS[b]}
                  </button>
                ))}
              </div>
            </CardHeader>
            {trendsQuery.data ? (
              <TrendChart points={trendsQuery.data.points} height={300} />
            ) : trendsQuery.isError ? (
              <ErrorState title="Trend alınamadı" message={trendsQuery.error.message} />
            ) : (
              <LoadingState message="Trend yükleniyor..." />
            )}
          </Card>

          <div className="grid gap-6 lg:grid-cols-3">
            <Card>
              <CardHeader><CardTitle>Hasar Türü</CardTitle></CardHeader>
              <DistributionBars ariaLabel="Hasar türü dağılımı" height={140} items={toDistribution(s.by_damage_type, DAMAGE_TYPE_LABELS, DAMAGE_TYPE_COLORS)} />
            </Card>
            <Card>
              <CardHeader><CardTitle>Öncelik</CardTitle></CardHeader>
              <DistributionBars ariaLabel="Öncelik dağılımı" height={200} items={toDistribution(s.by_priority_level, PRIORITY_LABELS, PRIORITY_COLORS)} />
            </Card>
            <Card>
              <CardHeader><CardTitle>Bakım Durumu</CardTitle></CardHeader>
              <DistributionBars ariaLabel="Bakım durumu dağılımı" height={200} items={toDistribution(s.by_status, STATUS_LABELS, STATUS_COLORS)} />
            </Card>
          </div>
        </>
      )}
    </div>
  );
}

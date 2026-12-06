import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { ChevronLeft, ChevronRight, Download, FileText, ImageOff, MapPinOff, Wrench } from "lucide-react";
import { Link, useNavigate } from "react-router-dom";

import { FilterBar } from "../../components/data/FilterBar";
import { EmptyState } from "../../components/feedback/EmptyState";
import { ErrorState } from "../../components/feedback/ErrorState";
import { LoadingState } from "../../components/feedback/LoadingState";
import { DemoBadge, PriorityBadge, StatusBadge } from "../../components/ui/Badge";
import { Button } from "../../components/ui/Button";
import { Card, CardDescription, CardHeader, CardTitle } from "../../components/ui/Card";
import { useDetectionFilters } from "../../hooks/useDetectionFilters";
import {
  DAMAGE_TYPE_LABELS,
  RAW_CLASS_LABELS,
  SOURCE_LABELS,
  formatCoordinate,
  formatDateTime,
  formatPercent,
} from "../../lib/format";
import {
  buildDetectionsExportUrl,
  buildDetectionsPdfUrl,
  buildEvidenceUrl,
  listDetections,
} from "../../services/apiClient";
import type { DetectionListParams } from "../../types/detections";

const PAGE_SIZE = 25;

const SORT_OPTIONS: { value: string; label: string }[] = [
  { value: "detected_at:desc", label: "En yeni" },
  { value: "detected_at:asc", label: "En eski" },
  { value: "priority_score:desc", label: "Öncelik (yüksek → düşük)" },
  { value: "confidence:desc", label: "Güven (yüksek → düşük)" },
];

const GPS_OPTIONS = [
  { value: "", label: "Tümü" },
  { value: "true", label: "GPS'li" },
  { value: "false", label: "GPS'siz" },
];

export function DetectionsPage() {
  const navigate = useNavigate();
  const { filters, setFilters, apiFilters, hasGps, searchParams, setParam } =
    useDetectionFilters();
  const page = Math.max(1, Number(searchParams.get("page") ?? "1") || 1);
  const sort = searchParams.get("sort") ?? "detected_at:desc";
  const [sortBy, sortDir] = sort.split(":") as [
    DetectionListParams["sort_by"],
    DetectionListParams["sort_dir"],
  ];

  const params: DetectionListParams = {
    ...apiFilters,
    sort_by: sortBy,
    sort_dir: sortDir,
    limit: PAGE_SIZE,
    offset: (page - 1) * PAGE_SIZE,
  };

  const listQuery = useQuery({
    queryKey: ["detections", "list", params],
    queryFn: () => listDetections(params),
    placeholderData: keepPreviousData,
    retry: false,
  });

  const total = listQuery.data?.total ?? 0;
  const pageCount = Math.max(1, Math.ceil(total / PAGE_SIZE));

  return (
    <div className="space-y-6">
      <Card>
        <CardHeader>
          <div>
            <CardTitle>Hasar Tespitleri</CardTitle>
            <CardDescription>
              Modelin kaydettiği tekilleştirilmiş hasar olayları. Güven skoru öncelik değildir.
            </CardDescription>
          </div>
          <div className="flex flex-wrap gap-2">
          <Link
            to="/maintenance"
            className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-[var(--rg-border)] bg-white px-3 text-xs font-medium text-[var(--rg-text-primary)] hover:bg-slate-50"
          >
            <Wrench className="h-3.5 w-3.5" aria-hidden="true" />
            Bakım Planı
          </Link>
          <a
            href={buildDetectionsPdfUrl(apiFilters)}
            download
            className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-[var(--rg-border)] bg-white px-3 text-xs font-medium text-[var(--rg-text-primary)] hover:bg-slate-50"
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
          actions={
            <>
              <div className="space-y-1">
                <label htmlFor="flt-gps" className="block text-xs font-semibold text-[var(--rg-text-secondary)]">
                  Konum
                </label>
                <select
                  id="flt-gps"
                  className="h-9 rounded-lg border border-[var(--rg-border)] bg-white px-2.5 text-sm"
                  value={hasGps === null ? "" : String(hasGps)}
                  onChange={(e) => setParam("has_gps", e.target.value || null)}
                >
                  {GPS_OPTIONS.map((o) => (
                    <option key={o.value} value={o.value}>{o.label}</option>
                  ))}
                </select>
              </div>
              <div className="space-y-1">
                <label htmlFor="flt-sort" className="block text-xs font-semibold text-[var(--rg-text-secondary)]">
                  Sıralama
                </label>
                <select
                  id="flt-sort"
                  className="h-9 rounded-lg border border-[var(--rg-border)] bg-white px-2.5 text-sm"
                  value={sort}
                  onChange={(e) => setParam("sort", e.target.value)}
                >
                  {SORT_OPTIONS.map((o) => (
                    <option key={o.value} value={o.value}>{o.label}</option>
                  ))}
                </select>
              </div>
            </>
          }
        />
      </Card>

      <Card padded={false}>
        {listQuery.isLoading && <div className="p-5"><LoadingState message="Tespitler yükleniyor..." /></div>}
        {listQuery.isError && (
          <div className="p-5">
            <ErrorState
              title="Tespitler alınamadı"
              message={listQuery.error.message}
              onRetry={() => void listQuery.refetch()}
            />
          </div>
        )}
        {listQuery.data && listQuery.data.items.length === 0 && (
          <div className="p-5">
            <EmptyState
              title="Kayıt bulunamadı"
              description="Seçili filtrelerle eşleşen tespit yok. Filtreleri temizleyin ya da yeni bir analiz başlatın."
              action={
                <Link to="/live-analysis" className="text-xs font-semibold text-[var(--rg-blue)] hover:underline">
                  Analiz başlat
                </Link>
              }
            />
          </div>
        )}
        {listQuery.data && listQuery.data.items.length > 0 && (
          <div className="relative overflow-x-auto">
            <table className="w-full min-w-[960px] text-left text-[13px]">
              <thead className="border-b border-[var(--rg-border)] bg-[var(--rg-bg)] text-xs text-[var(--rg-text-secondary)]">
                <tr>
                  <th scope="col" className="px-4 py-3 font-semibold">Kanıt</th>
                  <th scope="col" className="px-4 py-3 font-semibold">Hasar</th>
                  <th scope="col" className="px-4 py-3 font-semibold">Güven</th>
                  <th scope="col" className="px-4 py-3 font-semibold">Öncelik</th>
                  <th scope="col" className="px-4 py-3 font-semibold">Tarih</th>
                  <th scope="col" className="px-4 py-3 font-semibold">Konum</th>
                  <th scope="col" className="px-4 py-3 font-semibold">Durum</th>
                  <th scope="col" className="px-4 py-3 font-semibold"><span className="sr-only">İşlem</span></th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--rg-border)]">
                {listQuery.data.items.map((d) => (
                  <tr
                    key={d.id}
                    className="cursor-pointer hover:bg-slate-50/70"
                    onClick={(e) => {
                      if ((e.target as HTMLElement).closest("a, button")) return;
                      navigate(`/detections/${d.id}`);
                    }}
                  >
                    <td className="px-4 py-2.5">
                      {d.evidence ? (
                        <img
                          src={buildEvidenceUrl(d.evidence.id, "thumbnail")}
                          alt={`Tespit #${d.id} küçük resim`}
                          loading="lazy"
                          className="h-12 w-16 rounded border border-[var(--rg-border)] object-cover"
                        />
                      ) : (
                        <span className="flex h-12 w-16 items-center justify-center rounded border border-dashed border-[var(--rg-border)] text-slate-400">
                          <ImageOff className="h-4 w-4" aria-label="Kanıt yok" />
                        </span>
                      )}
                    </td>
                    <td className="px-4 py-2.5">
                      <p className="flex items-center gap-1.5 font-semibold text-[var(--rg-text-primary)]">
                        {DAMAGE_TYPE_LABELS[d.damage_type] ?? d.damage_type}
                        {d.source_type === "DEMO" && <DemoBadge />}
                      </p>
                      <p className="text-xs text-[var(--rg-text-secondary)]">
                        #{d.id} · {RAW_CLASS_LABELS[d.raw_class_name] ?? d.raw_class_name}
                      </p>
                    </td>
                    <td className="px-4 py-2.5 tabular-nums">{formatPercent(d.confidence)}</td>
                    <td className="px-4 py-2.5">
                      <div className="flex items-center gap-2">
                        <PriorityBadge priority={d.priority_level} />
                        <span className="tabular-nums text-xs text-[var(--rg-text-secondary)]">
                          {d.priority_score.toFixed(0)}
                        </span>
                      </div>
                    </td>
                    <td className="px-4 py-2.5 whitespace-nowrap">
                      {formatDateTime(d.detected_at)}
                      <p className="text-xs text-[var(--rg-text-secondary)]">
                        {SOURCE_LABELS[d.source_type] ?? d.source_type}
                      </p>
                    </td>
                    <td className="px-4 py-2.5 text-xs">
                      {d.latitude != null && d.longitude != null ? (
                        <span className="tabular-nums">{formatCoordinate(d.latitude, d.longitude)}</span>
                      ) : (
                        <span className="inline-flex items-center gap-1 text-[var(--rg-text-secondary)]">
                          <MapPinOff className="h-3.5 w-3.5" aria-hidden="true" /> GPS yok
                        </span>
                      )}
                    </td>
                    <td className="px-4 py-2.5"><StatusBadge status={d.status} /></td>
                    <td className="px-4 py-2.5 text-right">
                      <Link
                        to={`/detections/${d.id}`}
                        className="text-xs font-semibold text-[var(--rg-blue)] hover:underline"
                      >
                        Detay
                      </Link>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {listQuery.data && total > 0 && (
          <div className="flex flex-wrap items-center justify-between gap-3 border-t border-[var(--rg-border)] px-4 py-3 text-xs text-[var(--rg-text-secondary)]">
            <span>
              Toplam <strong className="text-[var(--rg-text-primary)]">{total}</strong> kayıt · Sayfa {page} / {pageCount}
            </span>
            <div className="flex gap-2">
              <Button
                variant="secondary"
                size="sm"
                disabled={page <= 1}
                icon={<ChevronLeft className="h-3.5 w-3.5" aria-hidden="true" />}
                onClick={() => setParam("page", String(page - 1))}
              >
                Önceki
              </Button>
              <Button
                variant="secondary"
                size="sm"
                disabled={page >= pageCount}
                icon={<ChevronRight className="h-3.5 w-3.5" aria-hidden="true" />}
                onClick={() => setParam("page", String(page + 1))}
              >
                Sonraki
              </Button>
            </div>
          </div>
        )}
      </Card>
    </div>
  );
}

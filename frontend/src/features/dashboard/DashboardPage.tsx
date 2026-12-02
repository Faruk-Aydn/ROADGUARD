import { useQuery } from "@tanstack/react-query";
import {
  AlertOctagon,
  CheckCircle2,
  Cpu,
  Database,
  Layers,
  RefreshCw,
  Server,
  Wrench,
} from "lucide-react";
import { useMemo, useState } from "react";
import { Link } from "react-router-dom";

import {
  DistributionBars,
  TrendChart,
} from "../../components/data/Charts";
import { StatCard } from "../../components/data/StatCard";
import { toDistribution } from "../../lib/chartData";
import { EmptyState } from "../../components/feedback/EmptyState";
import { ErrorState } from "../../components/feedback/ErrorState";
import { LoadingState } from "../../components/feedback/LoadingState";
import { PriorityBadge, StatusBadge } from "../../components/ui/Badge";
import { Button } from "../../components/ui/Button";
import { Card, CardDescription, CardHeader, CardTitle } from "../../components/ui/Card";
import {
  DAMAGE_TYPE_COLORS,
  DAMAGE_TYPE_LABELS,
  PRIORITY_COLORS,
  PRIORITY_LABELS,
  formatDateTime,
  formatPercent,
} from "../../lib/format";
import {
  getDashboardSummary,
  getDashboardTrends,
  getSystemHealth,
} from "../../services/apiClient";
import type { DetectionFilterParams } from "../../types/detections";

const RANGE_OPTIONS = [
  { value: "7", label: "Son 7 gün" },
  { value: "30", label: "Son 30 gün" },
  { value: "90", label: "Son 90 gün" },
  { value: "all", label: "Tüm zamanlar" },
];

function rangeToFilters(range: string): DetectionFilterParams {
  if (range === "all") return {};
  const from = new Date();
  from.setHours(0, 0, 0, 0);
  from.setDate(from.getDate() - Number(range) + 1);
  return { date_from: from.toISOString() };
}

function HealthRow({
  icon: Icon,
  label,
  ok,
  okText,
  badText,
}: {
  icon: typeof Server;
  label: string;
  ok: boolean | null;
  okText: string;
  badText: string;
}) {
  const color = ok === null ? "#64748B" : ok ? "#16A34A" : "#DC2626";
  return (
    <li className="flex items-center justify-between py-2 text-sm">
      <span className="flex items-center gap-2 text-[var(--rg-text-secondary)]">
        <Icon className="h-4 w-4" aria-hidden="true" />
        {label}
      </span>
      <span className="flex items-center gap-1.5 font-semibold" style={{ color }}>
        <span className="h-2 w-2 rounded-full" style={{ backgroundColor: color }} aria-hidden="true" />
        {ok ? okText : badText}
      </span>
    </li>
  );
}

export function DashboardPage() {
  const [range, setRange] = useState("30");
  const filters = useMemo(() => rangeToFilters(range), [range]);
  const bucket = range === "90" || range === "all" ? "week" : "day";

  const summaryQuery = useQuery({
    queryKey: ["dashboard", "summary", filters],
    queryFn: () => getDashboardSummary(filters),
    retry: false,
  });
  const trendsQuery = useQuery({
    queryKey: ["dashboard", "trends", filters, bucket],
    queryFn: () => getDashboardTrends(filters, bucket),
    retry: false,
  });
  const healthQuery = useQuery({
    queryKey: ["system", "health"],
    queryFn: getSystemHealth,
    staleTime: 30_000,
    retry: false,
  });

  const refreshAll = () => {
    void summaryQuery.refetch();
    void trendsQuery.refetch();
    void healthQuery.refetch();
  };

  const s = summaryQuery.data;
  const health = healthQuery.data;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <p className="text-sm text-[var(--rg-text-secondary)]">
          Tespit, bakım ve sistem durumunun özeti. Tüm değerler canlı API verisidir.
        </p>
        <div className="flex items-end gap-2">
          <div>
            <label htmlFor="dash-range" className="block text-xs font-semibold text-[var(--rg-text-secondary)]">
              Tarih aralığı
            </label>
            <select
              id="dash-range"
              value={range}
              onChange={(e) => setRange(e.target.value)}
              className="mt-1 h-9 rounded-lg border border-[var(--rg-border)] bg-white px-2.5 text-sm"
            >
              {RANGE_OPTIONS.map((o) => (
                <option key={o.value} value={o.value}>{o.label}</option>
              ))}
            </select>
          </div>
          <Button
            variant="secondary"
            size="sm"
            className="h-9"
            loading={summaryQuery.isFetching}
            icon={<RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />}
            onClick={refreshAll}
          >
            Yenile
          </Button>
        </div>
      </div>

      {summaryQuery.isLoading && <LoadingState message="Özet yükleniyor..." />}
      {summaryQuery.isError && (
        <ErrorState title="Özet alınamadı" message={summaryQuery.error.message} onRetry={refreshAll} />
      )}

      {s && (
        <>
          <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <StatCard
              label="Toplam tespit"
              value={s.total}
              icon={Layers}
              hint={`${s.with_gps} kayıt GPS'li${s.demo_count ? ` · ${s.demo_count} DEMO kaydı dahil` : ""}`}
            />
            <StatCard
              label="Açık kritik hasar"
              value={s.critical_open}
              icon={AlertOctagon}
              accent="#DC2626"
              hint="Kritik öncelik, bakımı tamamlanmamış"
            />
            <StatCard
              label="Bakım planlandı"
              value={s.by_status.PLANNED ?? 0}
              icon={Wrench}
              accent="#7C3AED"
            />
            <StatCard
              label="Tamamlanan bakım"
              value={s.by_status.COMPLETED ?? 0}
              icon={CheckCircle2}
              accent="#16A34A"
              hint={`Tamamlanma oranı ${formatPercent(s.completion_rate)}`}
            />
          </div>

          <div className="grid gap-6 xl:grid-cols-3">
            <Card className="xl:col-span-2">
              <CardHeader>
                <div>
                  <CardTitle>Tespit Trendi</CardTitle>
                  <CardDescription>{bucket === "day" ? "Günlük" : "Haftalık"} tespit sayısı (Türkiye saati)</CardDescription>
                </div>
              </CardHeader>
              {trendsQuery.isError ? (
                <ErrorState title="Trend alınamadı" message={trendsQuery.error.message} onRetry={() => void trendsQuery.refetch()} />
              ) : trendsQuery.data ? (
                <TrendChart points={trendsQuery.data.points} />
              ) : (
                <LoadingState message="Trend yükleniyor..." />
              )}
            </Card>
            <Card>
              <CardHeader>
                <div>
                  <CardTitle>Hasar Türü Dağılımı</CardTitle>
                  <CardDescription>Seçili aralıktaki tüm tespitler</CardDescription>
                </div>
              </CardHeader>
              <DistributionBars
                ariaLabel="Hasar türü dağılımı"
                height={120}
                items={toDistribution(s.by_damage_type, DAMAGE_TYPE_LABELS, DAMAGE_TYPE_COLORS)}
              />
              <p className="mt-4 mb-2 text-xs font-semibold text-[var(--rg-text-secondary)]">Öncelik dağılımı</p>
              <DistributionBars
                ariaLabel="Öncelik dağılımı"
                height={160}
                items={toDistribution(s.by_priority_level, PRIORITY_LABELS, PRIORITY_COLORS)}
              />
            </Card>
          </div>

          <div className="grid gap-6 xl:grid-cols-3">
            <Card className="xl:col-span-2" padded={false}>
              <div className="p-5 pb-0">
                <CardHeader>
                  <div>
                    <CardTitle>Son Tespitler</CardTitle>
                    <CardDescription>En yeni 5 kayıt</CardDescription>
                  </div>
                  <Link to="/detections" className="text-xs font-semibold text-[var(--rg-blue)] hover:underline">
                    Tümünü gör
                  </Link>
                </CardHeader>
              </div>
              {s.recent.length === 0 ? (
                <div className="p-5 pt-0">
                  <EmptyState compact title="Henüz tespit yok" description="Bir video veya görsel analizi başlatın." />
                </div>
              ) : (
                <ul className="divide-y divide-[var(--rg-border)]">
                  {s.recent.map((d) => (
                    <li key={d.id}>
                      <Link to={`/detections/${d.id}`} className="flex items-center justify-between gap-3 px-5 py-3 text-sm hover:bg-slate-50">
                        <span className="font-semibold text-[var(--rg-text-primary)]">
                          #{d.id} {DAMAGE_TYPE_LABELS[d.damage_type]}
                          <span className="ml-2 text-xs font-normal text-[var(--rg-text-secondary)]">
                            {formatDateTime(d.detected_at)}
                          </span>
                        </span>
                        <span className="flex items-center gap-2">
                          <PriorityBadge priority={d.priority_level} />
                          <StatusBadge status={d.status} />
                        </span>
                      </Link>
                    </li>
                  ))}
                </ul>
              )}
            </Card>

            <div className="space-y-6">
              <Card>
                <CardHeader>
                  <div>
                    <CardTitle>Kritik Olaylar</CardTitle>
                    <CardDescription>Bakım bekleyen en yüksek puanlılar</CardDescription>
                  </div>
                </CardHeader>
                {s.critical.length === 0 ? (
                  <p className="text-sm text-[var(--rg-text-secondary)]">Açık kritik olay yok.</p>
                ) : (
                  <ul className="space-y-2">
                    {s.critical.map((d) => (
                      <li key={d.id}>
                        <Link to={`/detections/${d.id}`} className="flex items-center justify-between rounded-lg border border-red-100 bg-red-50/60 px-3 py-2 text-sm hover:bg-red-50">
                          <span className="font-semibold text-[#991B1B]">#{d.id} {DAMAGE_TYPE_LABELS[d.damage_type]}</span>
                          <span className="tabular-nums text-xs text-[#991B1B]">{d.priority_score.toFixed(0)} puan</span>
                        </Link>
                      </li>
                    ))}
                  </ul>
                )}
              </Card>

              <Card>
                <CardHeader>
                  <div>
                    <CardTitle>Sistem Durumu</CardTitle>
                    <CardDescription>{health ? `Son kontrol ${formatDateTime(health.timestamp_utc)}` : "Kontrol ediliyor"}</CardDescription>
                  </div>
                </CardHeader>
                {healthQuery.isError ? (
                  <p className="text-sm text-[#DC2626]">Backend'e ulaşılamıyor.</p>
                ) : (
                  <ul className="divide-y divide-[var(--rg-border)]">
                    <HealthRow icon={Server} label="Backend" ok={health ? true : null} okText={`v${health?.version ?? ""}`} badText="Bekleniyor" />
                    <HealthRow icon={Database} label="Veritabanı" ok={health ? health.database.status === "connected" : null} okText="Bağlı" badText="Erişilemiyor" />
                    <HealthRow
                      icon={Cpu}
                      label="Görüntü işleme worker"
                      ok={health ? health.worker?.status === "online" : null}
                      okText={`Çevrimiçi · ${health?.worker?.queued_jobs ?? 0} kuyrukta`}
                      badText={health?.worker?.status === "stale" ? "Yanıt vermiyor" : "Çevrimdışı"}
                    />
                  </ul>
                )}
              </Card>
            </div>
          </div>
        </>
      )}
    </div>
  );
}

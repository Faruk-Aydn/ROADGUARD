import { useQuery } from "@tanstack/react-query";
import { Link, useNavigate, useSearchParams } from "react-router-dom";

import { EmptyState } from "../../components/feedback/EmptyState";
import { ErrorState } from "../../components/feedback/ErrorState";
import { LoadingState } from "../../components/feedback/LoadingState";
import {
  PriorityBadge,
  StatusBadge,
  type DetectionStatusValue,
  type PriorityLevelValue,
} from "../../components/ui/Badge";
import { Card, CardDescription, CardHeader, CardTitle } from "../../components/ui/Card";
import { RAW_CLASS_LABELS, formatPlainDate, formatTry } from "../../lib/format";
import { listWorkOrders } from "../../services/apiClient";
import type { WorkOrderFilter } from "../../types/analysis";

const FILTERS: { value: WorkOrderFilter; label: string }[] = [
  { value: "open", label: "Açık" },
  { value: "overdue", label: "Geciken" },
  { value: "completed", label: "Tamamlanan" },
  { value: "all", label: "Tümü" },
];

function Tile({ label, value, tone }: { label: string; value: string | number; tone?: "danger" }) {
  return (
    <div className="rounded-lg border border-[var(--rg-border)] bg-[var(--rg-surface)] p-4">
      <p className="text-xs text-[var(--rg-text-secondary)]">{label}</p>
      <p className={`mt-1 text-xl font-semibold ${tone === "danger" ? "text-[#DC2626]" : "text-[var(--rg-text-primary)]"}`}>
        {value}
      </p>
    </div>
  );
}

/** Maintenance plan: every work order with its detection, soonest planned date first. */
export function MaintenancePage() {
  const navigate = useNavigate();
  const [params, setParams] = useSearchParams();
  const raw = params.get("durum") as WorkOrderFilter | null;
  const filter: WorkOrderFilter = FILTERS.some((f) => f.value === raw) ? (raw as WorkOrderFilter) : "open";
  const query = useQuery({ queryKey: ["maintenance", filter], queryFn: () => listWorkOrders(filter) });
  const s = query.data?.summary;

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <Tile label="Açık iş emri" value={s?.open ?? "—"} />
        <Tile label="Geciken" value={s?.overdue ?? "—"} tone={s?.overdue ? "danger" : undefined} />
        <Tile label="Açık işlerin tahmini maliyeti" value={s ? formatTry(s.estimated_cost_open) : "—"} />
        <Tile label="Tamamlanan · gerçekleşen maliyet" value={s ? `${s.completed} · ${formatTry(s.actual_cost_completed)}` : "—"} />
      </div>

      <Card padded={false}>
        <div className="p-5 pb-0">
          <CardHeader>
            <div>
              <CardTitle>Bakım Planı</CardTitle>
              <CardDescription>
                Hasar detayından oluşturulan iş emirleri; planlanan tarihe göre sıralı. Geçmiş tarihli açık işler “Gecikmiş” görünür.
              </CardDescription>
            </div>
          </CardHeader>
          <div role="tablist" aria-label="İş emri filtresi" className="flex flex-wrap gap-2 pb-4">
            {FILTERS.map((f) => (
              <button
                key={f.value}
                role="tab"
                aria-selected={filter === f.value}
                onClick={() => setParams(f.value === "open" ? {} : { durum: f.value })}
                className={`h-8 rounded-lg border px-3 text-xs font-medium ${
                  filter === f.value
                    ? "border-[var(--rg-blue)] bg-blue-50 text-[var(--rg-blue)]"
                    : "border-[var(--rg-border)] bg-white text-[var(--rg-text-primary)] hover:bg-slate-50"
                }`}
              >
                {f.label}
              </button>
            ))}
          </div>
        </div>

        {query.isLoading && <div className="p-5"><LoadingState message="İş emirleri yükleniyor..." /></div>}
        {query.isError && <div className="p-5"><ErrorState message={query.error.message} onRetry={() => void query.refetch()} /></div>}
        {query.data && query.data.items.length === 0 && (
          <div className="p-5">
            <EmptyState
              compact
              title="Bu filtrede iş emri yok"
              description="İş emri, Hasar Tespitleri → bir tespit → “Bakım İş Emri” kartından oluşturulur."
            />
          </div>
        )}
        {query.data && query.data.items.length > 0 && (
          <div className="relative overflow-x-auto">
            <table className="w-full min-w-[760px] text-left text-sm">
              <thead className="border-y border-[var(--rg-border)] bg-[var(--rg-bg)] text-xs text-[var(--rg-text-secondary)]">
                <tr>
                  <th scope="col" className="px-5 py-2 font-semibold">Tespit</th>
                  <th scope="col" className="px-3 py-2 font-semibold">Hasar</th>
                  <th scope="col" className="px-3 py-2 font-semibold">Öncelik</th>
                  <th scope="col" className="px-3 py-2 font-semibold">Durum</th>
                  <th scope="col" className="px-3 py-2 font-semibold">Ekip</th>
                  <th scope="col" className="px-3 py-2 font-semibold">Planlanan</th>
                  <th scope="col" className="px-3 py-2 text-right font-semibold">Tahmini</th>
                  <th scope="col" className="px-5 py-2 text-right font-semibold">Gerçekleşen</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--rg-border)]">
                {query.data.items.map((wo) => (
                  <tr
                    key={wo.id}
                    className="cursor-pointer hover:bg-slate-50"
                    onClick={(e) => {
                      if (!(e.target as HTMLElement).closest("a")) navigate(`/detections/${wo.detection_id}`);
                    }}
                  >
                    <td className="px-5 py-2.5">
                      <Link to={`/detections/${wo.detection_id}`} className="font-medium text-[var(--rg-blue)] hover:underline">
                        #{wo.detection_id}
                      </Link>
                    </td>
                    <td className="px-3 py-2.5 text-xs">{RAW_CLASS_LABELS[wo.raw_class_name] ?? wo.raw_class_name}</td>
                    <td className="px-3 py-2.5"><PriorityBadge priority={wo.priority_level as PriorityLevelValue} /></td>
                    <td className="px-3 py-2.5"><StatusBadge status={wo.status as DetectionStatusValue} /></td>
                    <td className="px-3 py-2.5 text-xs">{wo.team ?? "—"}</td>
                    <td className={`px-3 py-2.5 text-xs whitespace-nowrap ${wo.overdue ? "font-semibold text-[#DC2626]" : ""}`}>
                      {formatPlainDate(wo.planned_date)}
                      {wo.overdue && " · Gecikmiş"}
                    </td>
                    <td className="px-3 py-2.5 text-right text-xs whitespace-nowrap">{formatTry(wo.estimated_cost)}</td>
                    <td className="px-5 py-2.5 text-right text-xs whitespace-nowrap">{formatTry(wo.actual_cost)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>
    </div>
  );
}

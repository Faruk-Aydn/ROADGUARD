import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { LucideIcon } from "lucide-react";

import { EmptyState } from "../feedback/EmptyState";
import type { DistributionItem } from "../../lib/chartData";
import { DAMAGE_TYPE_COLORS, DAMAGE_TYPE_LABELS, formatBucketDate } from "../../lib/format";
import type { TrendPoint } from "../../types/detections";

const AXIS_TICK = { fontSize: 11, fill: "#64748B" };
const GRID_STROKE = "#E2E8F0";

export function StatCard({
  label,
  value,
  hint,
  icon: Icon,
  accent = "var(--rg-blue)",
}: {
  label: string;
  value: string | number;
  hint?: string;
  icon: LucideIcon;
  accent?: string;
}) {
  return (
    <div className="rounded-[var(--rg-card-radius)] border border-[var(--rg-border)] bg-[var(--rg-surface)] p-5 shadow-xs">
      <div className="flex items-center justify-between">
        <span className="text-sm font-semibold text-[var(--rg-text-secondary)]">{label}</span>
        <Icon className="h-4 w-4" style={{ color: accent }} aria-hidden="true" />
      </div>
      <p className="mt-2 text-[28px] leading-none font-bold tabular-nums text-[var(--rg-text-primary)]">{value}</p>
      {hint && <p className="mt-1.5 text-xs text-[var(--rg-text-secondary)]">{hint}</p>}
    </div>
  );
}

export function TrendChart({ points, height = 260 }: { points: TrendPoint[]; height?: number }) {
  if (points.length === 0) {
    return <EmptyState compact title="Trend verisi yok" description="Seçili aralıkta tespit kaydı bulunmuyor." />;
  }
  const data = points.map((p) => ({
    label: formatBucketDate(p.bucket_start),
    Toplam: p.total,
    [DAMAGE_TYPE_LABELS.POTHOLE]: p.by_damage_type.POTHOLE ?? 0,
    [DAMAGE_TYPE_LABELS.CRACK]: p.by_damage_type.CRACK ?? 0,
  }));
  return (
    <div style={{ height }} role="img" aria-label="Zamana göre tespit sayısı grafiği">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data} margin={{ top: 8, right: 12, left: -16, bottom: 0 }}>
          <CartesianGrid stroke={GRID_STROKE} vertical={false} />
          <XAxis dataKey="label" tick={AXIS_TICK} tickLine={false} axisLine={{ stroke: GRID_STROKE }} />
          <YAxis allowDecimals={false} tick={AXIS_TICK} tickLine={false} axisLine={false} />
          <Tooltip contentStyle={{ fontSize: 12, borderRadius: 8, borderColor: GRID_STROKE }} />
          <Legend wrapperStyle={{ fontSize: 12 }} />
          <Line type="monotone" dataKey="Toplam" stroke="#172033" strokeWidth={2} dot={false} />
          <Line type="monotone" dataKey={DAMAGE_TYPE_LABELS.POTHOLE} stroke={DAMAGE_TYPE_COLORS.POTHOLE} strokeWidth={2} dot={false} />
          <Line type="monotone" dataKey={DAMAGE_TYPE_LABELS.CRACK} stroke={DAMAGE_TYPE_COLORS.CRACK} strokeWidth={2} dot={false} />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}


export function DistributionBars({
  items,
  height = 220,
  ariaLabel,
}: {
  items: DistributionItem[];
  height?: number;
  ariaLabel: string;
}) {
  if (items.every((i) => i.value === 0)) {
    return <EmptyState compact title="Veri yok" description="Seçili aralıkta kayıt bulunmuyor." />;
  }
  return (
    <div style={{ height }} role="img" aria-label={ariaLabel}>
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={items} layout="vertical" margin={{ top: 4, right: 24, left: 8, bottom: 0 }}>
          <CartesianGrid stroke={GRID_STROKE} horizontal={false} />
          <XAxis type="number" allowDecimals={false} tick={AXIS_TICK} tickLine={false} axisLine={false} />
          <YAxis type="category" dataKey="label" width={110} tick={AXIS_TICK} tickLine={false} axisLine={false} />
          <Tooltip
            cursor={{ fill: "#F4F6FA" }}
            formatter={(value) => [value, "Tespit"]}
            contentStyle={{ fontSize: 12, borderRadius: 8, borderColor: GRID_STROKE }}
          />
          <Bar dataKey="value" radius={[0, 4, 4, 0]} barSize={18}>
            {items.map((i) => (
              <Cell key={i.key} fill={i.color} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

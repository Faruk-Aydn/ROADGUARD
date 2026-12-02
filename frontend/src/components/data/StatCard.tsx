import type { LucideIcon } from "lucide-react";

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

import type { LucideIcon } from "lucide-react";

import { Card, CardDescription, CardHeader, CardTitle } from "./Card";

export interface ModulePlaceholderProps {
  title: string;
  description: string;
  plannedPhase: string;
  icon: LucideIcon;
  requirements: string[];
}

export function ModulePlaceholder({
  title,
  description,
  plannedPhase,
  icon: Icon,
  requirements,
}: ModulePlaceholderProps) {
  return (
    <Card>
      <CardHeader>
        <div className="flex items-start gap-3">
          <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-lg bg-[var(--rg-blue-light)] text-[var(--rg-blue)]">
            <Icon className="h-5 w-5" aria-hidden="true" />
          </div>
          <div>
            <CardTitle>{title}</CardTitle>
            <CardDescription>{description}</CardDescription>
          </div>
        </div>
        <span className="rounded-full border border-slate-200 bg-slate-50 px-3 py-1 text-xs font-medium text-[var(--rg-text-secondary)]">
          Planlanan Aşama: {plannedPhase}
        </span>
      </CardHeader>

      <div className="space-y-3">
        <p className="text-sm text-[var(--rg-text-secondary)]">
          Bu modülün backend API uç noktaları ve gerçek veri akışı henüz entegre edilmediği için
          örnek veya tahmini veri gösterilmemektedir.
        </p>
        <div className="rounded-lg border border-[var(--rg-border)] bg-[var(--rg-bg)] p-4">
          <h3 className="text-xs font-semibold uppercase tracking-wide text-[var(--rg-text-secondary)]">
            Planlanan Gerçek İşlevler
          </h3>
          <ul className="mt-2 list-disc space-y-1 pl-5 text-sm text-[var(--rg-text-primary)]">
            {requirements.map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ul>
        </div>
      </div>
    </Card>
  );
}

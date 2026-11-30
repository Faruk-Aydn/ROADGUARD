import type { ReactNode } from "react";
import { Inbox } from "lucide-react";

export interface EmptyStateProps {
  title: string;
  description?: string;
  action?: ReactNode;
  compact?: boolean;
}

export function EmptyState({ title, description, action, compact = false }: EmptyStateProps) {
  return (
    <div
      className={[
        "flex flex-col items-center justify-center rounded-lg border border-dashed border-[var(--rg-border)] bg-[var(--rg-bg)] text-center",
        compact ? "px-4 py-6" : "px-6 py-10",
      ].join(" ")}
    >
      <div className="flex h-10 w-10 items-center justify-center rounded-full bg-white text-[var(--rg-text-secondary)] shadow-xs">
        <Inbox className="h-5 w-5" aria-hidden="true" />
      </div>
      <p className="mt-3 text-sm font-semibold text-[var(--rg-text-primary)]">{title}</p>
      {description && (
        <p className="mt-1 max-w-md text-xs text-[var(--rg-text-secondary)]">{description}</p>
      )}
      {action && <div className="mt-4">{action}</div>}
    </div>
  );
}

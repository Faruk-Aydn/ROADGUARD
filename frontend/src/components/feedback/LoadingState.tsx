import { Loader2 } from "lucide-react";

export interface LoadingStateProps {
  message?: string;
  fullScreen?: boolean;
}

export function LoadingState({
  message = "Veriler yükleniyor...",
  fullScreen = false,
}: LoadingStateProps) {
  return (
    <div
      role="status"
      aria-live="polite"
      className={[
        "flex flex-col items-center justify-center gap-3 text-center",
        fullScreen ? "min-h-screen bg-[var(--rg-bg)] p-6" : "py-12 px-4",
      ].join(" ")}
    >
      <Loader2 className="h-7 w-7 animate-spin text-[var(--rg-blue)]" aria-hidden="true" />
      <p className="text-sm font-medium text-[var(--rg-text-secondary)]">{message}</p>
    </div>
  );
}

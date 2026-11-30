import { AlertCircle, RefreshCw } from "lucide-react";

import { Button } from "../ui/Button";

export interface ErrorStateProps {
  title?: string;
  message: string;
  code?: string;
  onRetry?: () => void;
}

export function ErrorState({
  title = "Bir hata oluştu",
  message,
  code,
  onRetry,
}: ErrorStateProps) {
  return (
    <div
      role="alert"
      className="flex flex-col items-start justify-between gap-4 rounded-[var(--rg-card-radius)] border border-red-200 bg-red-50 p-4 sm:flex-row sm:items-center"
    >
      <div className="flex items-start gap-3">
        <AlertCircle className="mt-0.5 h-5 w-5 shrink-0 text-[#DC2626]" aria-hidden="true" />
        <div>
          <p className="text-sm font-semibold text-[#DC2626]">
            {title}
            {code ? ` (${code})` : ""}
          </p>
          <p className="mt-0.5 text-xs text-red-700">{message}</p>
        </div>
      </div>
      {onRetry && (
        <Button
          variant="secondary"
          size="sm"
          icon={<RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />}
          onClick={onRetry}
        >
          Tekrar Dene
        </Button>
      )}
    </div>
  );
}

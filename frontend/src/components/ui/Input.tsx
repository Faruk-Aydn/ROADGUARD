import type { InputHTMLAttributes } from "react";
import { useId } from "react";

export interface InputProps extends InputHTMLAttributes<HTMLInputElement> {
  label: string;
  error?: string | null;
  hint?: string;
}

export function Input({ label, error, hint, id, className = "", ...rest }: InputProps) {
  const generatedId = useId();
  const inputId = id ?? generatedId;

  return (
    <div className="space-y-1.5">
      <label
        htmlFor={inputId}
        className="block text-xs font-semibold text-[var(--rg-text-primary)]"
      >
        {label}
      </label>
      <input
        id={inputId}
        aria-invalid={error ? true : undefined}
        className={[
          "block h-10 w-full rounded-lg border bg-white px-3 text-sm text-[var(--rg-text-primary)] transition-colors outline-none",
          "placeholder:text-slate-400 focus:ring-2",
          error
            ? "border-[#DC2626] focus:border-[#DC2626] focus:ring-red-500/20"
            : "border-[var(--rg-border)] focus:border-[var(--rg-blue)] focus:ring-blue-500/20",
          className,
        ].join(" ")}
        {...rest}
      />
      {error && (
        <p role="alert" className="text-xs text-[#DC2626]">
          {error}
        </p>
      )}
      {!error && hint && <p className="text-xs text-[var(--rg-text-secondary)]">{hint}</p>}
    </div>
  );
}

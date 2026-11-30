import type { ButtonHTMLAttributes, ReactNode } from "react";
import { Loader2 } from "lucide-react";

export type ButtonVariant = "primary" | "secondary" | "danger" | "ghost";
export type ButtonSize = "sm" | "md" | "lg";

export interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: ButtonVariant;
  size?: ButtonSize;
  loading?: boolean;
  icon?: ReactNode;
}

const VARIANT_CLASSES: Record<ButtonVariant, string> = {
  primary:
    "bg-[var(--rg-blue)] text-white border border-transparent hover:bg-blue-700 focus-visible:ring-2 focus-visible:ring-blue-500/40",
  secondary:
    "bg-white text-[var(--rg-text-primary)] border border-[var(--rg-border)] hover:bg-slate-50 focus-visible:ring-2 focus-visible:ring-slate-400/30",
  danger:
    "bg-[#DC2626] text-white border border-transparent hover:bg-red-700 focus-visible:ring-2 focus-visible:ring-red-500/40",
  ghost:
    "bg-transparent text-[var(--rg-text-secondary)] border border-transparent hover:bg-slate-100 hover:text-[var(--rg-text-primary)] focus-visible:ring-2 focus-visible:ring-slate-400/30",
};

const SIZE_CLASSES: Record<ButtonSize, string> = {
  sm: "h-8 px-3 text-xs gap-1.5",
  md: "h-10 px-4 text-sm gap-2",
  lg: "h-11 px-5 text-sm gap-2",
};

export function Button({
  variant = "primary",
  size = "md",
  loading = false,
  disabled = false,
  icon,
  children,
  className = "",
  type = "button",
  ...rest
}: ButtonProps) {
  const isDisabled = disabled || loading;

  return (
    <button
      type={type}
      disabled={isDisabled}
      aria-busy={loading || undefined}
      className={[
        "inline-flex items-center justify-center rounded-lg font-medium transition-colors outline-none",
        "disabled:cursor-not-allowed disabled:opacity-55",
        VARIANT_CLASSES[variant],
        SIZE_CLASSES[size],
        className,
      ].join(" ")}
      {...rest}
    >
      {loading ? <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" /> : icon}
      <span>{children}</span>
    </button>
  );
}

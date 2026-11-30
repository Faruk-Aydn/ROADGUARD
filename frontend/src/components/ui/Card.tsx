import type { HTMLAttributes, ReactNode } from "react";

export interface CardProps extends HTMLAttributes<HTMLDivElement> {
  children: ReactNode;
  padded?: boolean;
}

export function Card({ children, padded = true, className = "", ...rest }: CardProps) {
  return (
    <div
      className={[
        "rounded-[var(--rg-card-radius)] border border-[var(--rg-border)] bg-[var(--rg-surface)] shadow-xs",
        padded ? "p-5" : "",
        className,
      ].join(" ")}
      {...rest}
    >
      {children}
    </div>
  );
}

export function CardHeader({
  children,
  className = "",
}: {
  children: ReactNode;
  className?: string;
}) {
  return (
    <div
      className={[
        "mb-4 flex flex-wrap items-start justify-between gap-3 border-b border-[var(--rg-border)] pb-3.5",
        className,
      ].join(" ")}
    >
      {children}
    </div>
  );
}

export function CardTitle({
  children,
  className = "",
}: {
  children: ReactNode;
  className?: string;
}) {
  return (
    <h2 className={["text-base font-semibold text-[var(--rg-text-primary)]", className].join(" ")}>
      {children}
    </h2>
  );
}

export function CardDescription({
  children,
  className = "",
}: {
  children: ReactNode;
  className?: string;
}) {
  return (
    <p className={["mt-0.5 text-xs text-[var(--rg-text-secondary)]", className].join(" ")}>
      {children}
    </p>
  );
}

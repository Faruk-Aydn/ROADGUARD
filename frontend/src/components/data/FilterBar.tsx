import { RotateCcw, Search } from "lucide-react";
import type { ReactNode } from "react";

import { Button } from "../ui/Button";
import {
  DAMAGE_TYPE_LABELS,
  PRIORITY_LABELS,
  STATUS_LABELS,
} from "../../lib/format";
import type { FilterField, FilterState } from "../../lib/filters";


const SELECT_CLASS =
  "block h-9 w-full rounded-lg border border-[var(--rg-border)] bg-white px-2.5 text-sm text-[var(--rg-text-primary)] outline-none focus:border-[var(--rg-blue)] focus:ring-2 focus:ring-blue-500/20";

function Field({ label, htmlFor, children }: { label: string; htmlFor: string; children: ReactNode }) {
  return (
    <div className="min-w-[140px] flex-1 space-y-1">
      <label htmlFor={htmlFor} className="block text-xs font-semibold text-[var(--rg-text-secondary)]">
        {label}
      </label>
      {children}
    </div>
  );
}

export interface FilterBarProps {
  value: FilterState;
  onChange: (next: FilterState) => void;
  fields?: FilterField[];
  actions?: ReactNode;
}

const ALL_FIELDS: FilterField[] = [
  "q",
  "damage_type",
  "priority_level",
  "status",
  "date_from",
  "date_to",
  "min_confidence",
];

export function FilterBar({ value, onChange, fields = ALL_FIELDS, actions }: FilterBarProps) {
  const show = (field: FilterField) => fields.includes(field);
  const set = (field: FilterField, next: string) => onChange({ ...value, [field]: next });
  const isDirty = fields.some((f) => value[f] !== "");

  return (
    <div className="flex flex-wrap items-end gap-3" role="search" aria-label="Tespit filtreleri">
      {show("q") && (
        <Field label="Ara" htmlFor="flt-q">
          <div className="relative">
            <Search className="pointer-events-none absolute top-2.5 left-2.5 h-4 w-4 text-slate-400" aria-hidden="true" />
            <input
              id="flt-q"
              type="search"
              value={value.q}
              placeholder="ID, kaynak adı..."
              maxLength={100}
              onChange={(e) => set("q", e.target.value)}
              className={`${SELECT_CLASS} pl-8`}
            />
          </div>
        </Field>
      )}
      {show("damage_type") && (
        <Field label="Hasar türü" htmlFor="flt-type">
          <select id="flt-type" className={SELECT_CLASS} value={value.damage_type} onChange={(e) => set("damage_type", e.target.value)}>
            <option value="">Tümü</option>
            {Object.entries(DAMAGE_TYPE_LABELS).map(([k, label]) => (
              <option key={k} value={k}>{label}</option>
            ))}
          </select>
        </Field>
      )}
      {show("priority_level") && (
        <Field label="Öncelik" htmlFor="flt-prio">
          <select id="flt-prio" className={SELECT_CLASS} value={value.priority_level} onChange={(e) => set("priority_level", e.target.value)}>
            <option value="">Tümü</option>
            {Object.entries(PRIORITY_LABELS).map(([k, label]) => (
              <option key={k} value={k}>{label}</option>
            ))}
          </select>
        </Field>
      )}
      {show("status") && (
        <Field label="Durum" htmlFor="flt-status">
          <select id="flt-status" className={SELECT_CLASS} value={value.status} onChange={(e) => set("status", e.target.value)}>
            <option value="">Tümü</option>
            {Object.entries(STATUS_LABELS).map(([k, label]) => (
              <option key={k} value={k}>{label}</option>
            ))}
          </select>
        </Field>
      )}
      {show("date_from") && (
        <Field label="Başlangıç" htmlFor="flt-from">
          <input id="flt-from" type="date" className={SELECT_CLASS} value={value.date_from} max={value.date_to || undefined} onChange={(e) => set("date_from", e.target.value)} />
        </Field>
      )}
      {show("date_to") && (
        <Field label="Bitiş" htmlFor="flt-to">
          <input id="flt-to" type="date" className={SELECT_CLASS} value={value.date_to} min={value.date_from || undefined} onChange={(e) => set("date_to", e.target.value)} />
        </Field>
      )}
      {show("min_confidence") && (
        <Field label="Min. güven" htmlFor="flt-conf">
          <select id="flt-conf" className={SELECT_CLASS} value={value.min_confidence} onChange={(e) => set("min_confidence", e.target.value)}>
            <option value="">Tümü</option>
            {["0.35", "0.5", "0.7", "0.9"].map((v) => (
              <option key={v} value={v}>%{Math.round(Number(v) * 100)} ve üzeri</option>
            ))}
          </select>
        </Field>
      )}
      <div className="flex flex-wrap items-end gap-2">
        <Button
          variant="ghost"
          size="sm"
          disabled={!isDirty}
          icon={<RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />}
          onClick={() => onChange({ ...value, ...Object.fromEntries(fields.map((f) => [f, ""])) })}
        >
          Temizle
        </Button>
        {actions}
      </div>
    </div>
  );
}

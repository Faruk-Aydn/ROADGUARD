import { useState, type FormEvent } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ClipboardCheck, Save } from "lucide-react";

import { Button } from "../../components/ui/Button";
import { Card, CardDescription, CardHeader, CardTitle } from "../../components/ui/Card";
import { formatDateTime, formatPlainDate, formatTry } from "../../lib/format";
import { getWorkOrder, saveWorkOrder } from "../../services/apiClient";
import type { DetectionDetailResponse, WorkOrder, WorkOrderInput } from "../../types/analysis";

const INPUT =
  "h-9 w-full rounded-lg border border-[var(--rg-border)] bg-white px-3 text-sm outline-none focus:border-[var(--rg-blue)] focus:ring-2 focus:ring-blue-500/20";

interface FormState {
  team: string;
  planned_date: string;
  estimated_cost: string;
  actual_cost: string;
  description: string;
}

function toForm(wo: WorkOrder | null | undefined): FormState {
  return {
    team: wo?.team ?? "",
    planned_date: wo?.planned_date ?? "",
    estimated_cost: wo?.estimated_cost != null ? String(wo.estimated_cost).replace(".", ",") : "",
    actual_cost: wo?.actual_cost != null ? String(wo.actual_cost).replace(".", ",") : "",
    description: wo?.description ?? "",
  };
}

function parseCost(raw: string): number | null | "invalid" {
  const text = raw.trim().replace(/\s/g, "").replace(",", ".");
  if (!text) return null;
  const value = Number(text);
  return Number.isFinite(value) && value >= 0 ? Math.round(value * 100) / 100 : "invalid";
}

/** Work order (team, planned date, costs) for one detection. */
export function WorkOrderCard({ det }: { det: DetectionDetailResponse }) {
  const queryClient = useQueryClient();
  const key = ["detections", "work-order", det.id];
  const query = useQuery({ queryKey: key, queryFn: () => getWorkOrder(det.id) });
  const [form, setForm] = useState<FormState | null>(null);
  const [formError, setFormError] = useState<string | null>(null);
  const current = form ?? toForm(query.data);

  const mutation = useMutation({
    mutationFn: (input: WorkOrderInput) => saveWorkOrder(det.id, input),
    onSuccess: (wo) => {
      queryClient.setQueryData(key, wo);
      setForm(null);
      void queryClient.invalidateQueries({ queryKey: ["detections", "detail", String(det.id)] });
      void queryClient.invalidateQueries({ queryKey: ["detections", "list"] });
      void queryClient.invalidateQueries({ queryKey: ["maintenance"] });
      void queryClient.invalidateQueries({ queryKey: ["dashboard"] });
    },
  });

  const set = (field: keyof FormState) => (value: string) => setForm({ ...current, [field]: value });

  const submit = (e: FormEvent) => {
    e.preventDefault();
    const estimated = parseCost(current.estimated_cost);
    const actual = parseCost(current.actual_cost);
    if (estimated === "invalid" || actual === "invalid") {
      setFormError("Maliyet 0 veya daha büyük bir sayı olmalı.");
      return;
    }
    setFormError(null);
    mutation.mutate({
      team: current.team.trim() || null,
      planned_date: current.planned_date || null,
      estimated_cost: estimated,
      actual_cost: actual,
      description: current.description.trim() || null,
    });
  };

  const wo = query.data;
  const disabled = det.status === "INVALID";

  return (
    <Card>
      <CardHeader>
        <div>
          <CardTitle>Bakım İş Emri</CardTitle>
          <CardDescription>
            {wo
              ? `${wo.created_by_name ?? "Bilinmeyen kullanıcı"} · ${formatDateTime(wo.created_at)}`
              : "Kaydedince tespit “Bakım Planlandı” durumuna geçer"}
          </CardDescription>
        </div>
        {wo?.overdue && (
          <span className="rounded-full bg-red-50 px-2 py-0.5 text-xs font-semibold text-[#DC2626]">Gecikmiş</span>
        )}
        {wo?.completed_at && (
          <span className="inline-flex items-center gap-1 text-xs text-[#16A34A]">
            <ClipboardCheck className="h-3.5 w-3.5" aria-hidden="true" />
            Tamamlandı {formatDateTime(wo.completed_at)}
          </span>
        )}
      </CardHeader>

      {disabled ? (
        <p className="text-sm text-[var(--rg-text-secondary)]">Geçersiz işaretlenen tespit için iş emri açılamaz.</p>
      ) : query.isLoading ? (
        <p className="text-sm text-[var(--rg-text-secondary)]">Yükleniyor…</p>
      ) : (
        <form className="grid gap-3 sm:grid-cols-2" onSubmit={submit} aria-label="Bakım iş emri">
          <label className="text-xs font-medium text-[var(--rg-text-secondary)]">
            Ekip
            <input className={`${INPUT} mt-1`} maxLength={120} value={current.team}
              onChange={(e) => set("team")(e.target.value)} placeholder="Örn. Asfalt Ekibi 2" />
          </label>
          <label className="text-xs font-medium text-[var(--rg-text-secondary)]">
            Planlanan tarih
            <input type="date" className={`${INPUT} mt-1`} value={current.planned_date}
              onChange={(e) => set("planned_date")(e.target.value)} />
          </label>
          <label className="text-xs font-medium text-[var(--rg-text-secondary)]">
            Tahmini maliyet (₺)
            <input inputMode="decimal" className={`${INPUT} mt-1`} value={current.estimated_cost}
              onChange={(e) => set("estimated_cost")(e.target.value)} placeholder="0,00" />
          </label>
          <label className="text-xs font-medium text-[var(--rg-text-secondary)]">
            Gerçekleşen maliyet (₺)
            <input inputMode="decimal" className={`${INPUT} mt-1`} value={current.actual_cost}
              onChange={(e) => set("actual_cost")(e.target.value)} placeholder="Tamamlanınca" />
          </label>
          <label className="text-xs font-medium text-[var(--rg-text-secondary)] sm:col-span-2">
            Açıklama
            <textarea className={`${INPUT} mt-1 h-16 py-2`} maxLength={2000} value={current.description}
              onChange={(e) => set("description")(e.target.value)} placeholder="Yapılacak iş, malzeme, trafik düzenlemesi…" />
          </label>
          <div className="flex flex-wrap items-center gap-3 sm:col-span-2">
            <Button type="submit" size="sm" loading={mutation.isPending}
              icon={<Save className="h-3.5 w-3.5" aria-hidden="true" />}>
              {wo ? "İş Emrini Güncelle" : "İş Emri Oluştur"}
            </Button>
            {wo && (
              <span className="text-xs text-[var(--rg-text-secondary)]">
                Plan: {formatPlainDate(wo.planned_date)} · Tahmini {formatTry(wo.estimated_cost)}
                {wo.actual_cost != null && <> · Gerçekleşen {formatTry(wo.actual_cost)}</>}
              </span>
            )}
          </div>
          {(formError || mutation.isError) && (
            <p role="alert" className="text-xs text-[#DC2626] sm:col-span-2">
              {formError ?? mutation.error?.message}
            </p>
          )}
        </form>
      )}
    </Card>
  );
}

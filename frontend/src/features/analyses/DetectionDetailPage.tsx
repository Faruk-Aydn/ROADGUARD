import { useState } from "react";
import { Link, useParams } from "react-router-dom";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowLeft, CheckCircle2, ClipboardList, MessageSquarePlus, XCircle, Wrench } from "lucide-react";

import { ErrorState } from "../../components/feedback/ErrorState";
import { LoadingState } from "../../components/feedback/LoadingState";
import { DemoBadge, PriorityBadge, StatusBadge, type DetectionStatusValue } from "../../components/ui/Badge";
import { Button } from "../../components/ui/Button";
import { Card, CardDescription, CardHeader, CardTitle } from "../../components/ui/Card";
import { ConfirmDialog } from "../../components/ui/ConfirmDialog";
import {
  DAMAGE_TYPE_LABELS,
  RAW_CLASS_LABELS,
  SOURCE_LABELS,
  STATUS_LABELS,
  formatCoordinate,
  formatDateTime,
  formatPercent,
} from "../../lib/format";
import {
  addDetectionNote,
  buildEvidenceUrl,
  getDetectionDetail,
  updateDetectionStatus,
} from "../../services/apiClient";
import type { DetectionDetailResponse, EvidenceVariant } from "../../types/analysis";
import { WorkOrderCard } from "../maintenance/WorkOrderCard";
import { NearbyDetections } from "./NearbyDetections";

const COMPONENT_LABELS: Record<string, string> = {
  severity: "Hasar şiddeti",
  size: "Tahmini büyüklük",
  recurrence: "Tekrarlanma sıklığı",
  location: "Konum önemi",
};

const STATUS_ACTIONS: {
  status: DetectionStatusValue;
  label: string;
  icon: typeof Wrench;
  variant: "primary" | "secondary" | "danger";
}[] = [
  { status: "PENDING", label: "İncelenecek", icon: ClipboardList, variant: "secondary" },
  { status: "PLANNED", label: "Bakım Planla", icon: Wrench, variant: "primary" },
  { status: "COMPLETED", label: "Tamamlandı", icon: CheckCircle2, variant: "secondary" },
  { status: "INVALID", label: "Geçersiz Tespit", icon: XCircle, variant: "danger" },
];

function InfoTile({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="rounded-lg border border-[var(--rg-border)] bg-[var(--rg-bg)] p-3">
      <p className="text-xs text-[var(--rg-text-secondary)]">{label}</p>
      <div className="mt-1 text-sm font-semibold text-[var(--rg-text-primary)]">{children}</div>
    </div>
  );
}

function PriorityExplanation({ det }: { det: DetectionDetailResponse }) {
  const breakdown = det.priority_breakdown as {
    components?: Record<string, { value: number; normalized_weight: number; contribution: number }>;
    missing_components?: string[];
    decision_support_disclaimer?: string;
  };
  const components = Object.entries(breakdown.components ?? {});
  const missing = breakdown.missing_components ?? [];

  return (
    <div className="space-y-3 text-xs">
      {components.map(([name, c]) => (
        <div key={name}>
          <div className="flex justify-between text-[var(--rg-text-primary)]">
            <span className="font-medium">{COMPONENT_LABELS[name] ?? name}</span>
            <span className="tabular-nums">
              +{c.contribution.toFixed(1)} puan
              <span className="text-[var(--rg-text-secondary)]"> (ağırlık %{(c.normalized_weight * 100).toFixed(0)})</span>
            </span>
          </div>
          <div className="mt-1 h-1.5 overflow-hidden rounded-full bg-slate-100">
            <div className="h-full rounded-full bg-[var(--rg-blue)]" style={{ width: `${Math.min(100, c.value * 100)}%` }} />
          </div>
        </div>
      ))}
      {missing.length > 0 && (
        <p className="text-[var(--rg-text-secondary)]">
          Hesaba katılmayan bileşenler (veri yok):{" "}
          {missing.map((m) => COMPONENT_LABELS[m] ?? m).join(", ")}. Ağırlıklar mevcut bileşenlere göre normalize edildi.
        </p>
      )}
      <p className="rounded-md bg-amber-50 p-2 text-amber-800">
        {breakdown.decision_support_disclaimer ??
          "Açıklanabilir karar destek skorudur; mühendislik değerlendirmesi yerine geçmez."}
      </p>
    </div>
  );
}

export function DetectionDetailPage() {
  const { detectionId = "" } = useParams<{ detectionId: string }>();
  const queryClient = useQueryClient();
  const [variant, setVariant] = useState<EvidenceVariant>("annotated");
  const [pendingStatus, setPendingStatus] = useState<DetectionStatusValue | null>(null);
  const [note, setNote] = useState("");

  const detailKey = ["detections", "detail", detectionId];
  const detailQuery = useQuery({
    queryKey: detailKey,
    queryFn: () => getDetectionDetail(detectionId),
    enabled: Boolean(detectionId),
    retry: false,
  });

  const invalidateLists = () => {
    void queryClient.invalidateQueries({ queryKey: ["detections", "list"] });
    void queryClient.invalidateQueries({ queryKey: ["dashboard"] });
    void queryClient.invalidateQueries({ queryKey: ["map"] });
    void queryClient.invalidateQueries({ queryKey: ["maintenance"] });
    void queryClient.invalidateQueries({ queryKey: ["detections", "work-order"] });
  };

  const statusMutation = useMutation({
    mutationFn: (status: DetectionStatusValue) => updateDetectionStatus(detectionId, status),
    onSuccess: (data) => {
      queryClient.setQueryData(detailKey, data);
      setPendingStatus(null);
      invalidateLists();
    },
  });

  const noteMutation = useMutation({
    mutationFn: (text: string) => addDetectionNote(detectionId, text),
    onSuccess: () => {
      setNote("");
      void queryClient.invalidateQueries({ queryKey: detailKey });
    },
  });

  const backLink = (
    <Link
      to="/detections"
      className="inline-flex items-center gap-1.5 text-xs font-medium text-[var(--rg-blue)] hover:underline"
    >
      <ArrowLeft className="h-3.5 w-3.5" aria-hidden="true" />
      Hasar Tespitlerine Dön
    </Link>
  );

  if (detailQuery.isLoading) return <LoadingState message="Tespit detayı yükleniyor..." />;
  if (detailQuery.isError) {
    return (
      <div className="space-y-4">
        {backLink}
        <ErrorState
          title="Tespit Detayı Alınamadı"
          message={detailQuery.error.message}
          onRetry={() => void detailQuery.refetch()}
        />
      </div>
    );
  }

  const det = detailQuery.data;
  if (!det) return null;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center gap-4">
        {backLink}
        {det.session_id && (
          <Link to={`/live-analysis/${det.session_id}`} className="text-xs font-medium text-[var(--rg-text-secondary)] hover:underline">
            Analiz #{det.session_id}
          </Link>
        )}
      </div>

      <div className="grid gap-6 xl:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
        <Card>
          <CardHeader>
            <div>
              <CardTitle>Kanıt Görselleri</CardTitle>
              <CardDescription>Olay anında kaydedilen gerçek kare</CardDescription>
            </div>
            <div className="flex flex-wrap gap-1.5">
              {(["annotated", "original"] as const).map((v) => (
                <Button key={v} size="sm" variant={variant === v ? "primary" : "secondary"} onClick={() => setVariant(v)}>
                  {v === "annotated" ? "İşaretli" : "Orijinal"}
                </Button>
              ))}
            </div>
          </CardHeader>
          {det.evidence ? (
            <div className="overflow-hidden rounded-lg border border-[var(--rg-border)] bg-slate-950/5 p-2 text-center">
              <img
                src={buildEvidenceUrl(det.evidence.id, variant)}
                alt={`Tespit #${det.id} ${variant === "annotated" ? "işaretli" : "orijinal"} kanıt görseli`}
                className="mx-auto max-h-[480px] rounded object-contain"
              />
            </div>
          ) : (
            <p className="text-sm text-[var(--rg-text-secondary)]">Bu tespit için kanıt görseli bulunmuyor.</p>
          )}
          {det.video_position_ms !== null && (
            <p className="mt-2 text-xs text-[var(--rg-text-secondary)]">
              Video zamanı: {(det.video_position_ms / 1000).toFixed(1)} sn
            </p>
          )}
        </Card>

        <div className="space-y-6">
          <Card>
            <CardHeader>
              <div>
                <CardTitle>
                  Tespit #{det.id} — {DAMAGE_TYPE_LABELS[det.damage_type] ?? det.damage_type}
                </CardTitle>
                <CardDescription>{RAW_CLASS_LABELS[det.raw_class_name] ?? det.raw_class_name}</CardDescription>
              </div>
              <div className="flex items-center gap-2">
                {det.source_type === "DEMO" && <DemoBadge />}
                <PriorityBadge priority={det.priority_level} />
                <StatusBadge status={det.status} />
              </div>
            </CardHeader>
            <div className="grid gap-3 sm:grid-cols-2">
              <InfoTile label="Model güveni">{formatPercent(det.confidence)}</InfoTile>
              <InfoTile label="Öncelik puanı">{det.priority_score.toFixed(1)} / 100</InfoTile>
              <InfoTile label="Tespit zamanı">{formatDateTime(det.detected_at)}</InfoTile>
              <InfoTile label="GPS koordinatı">
                {formatCoordinate(det.latitude, det.longitude)}
                {det.latitude != null && (
                  <span className="block text-xs font-normal text-[var(--rg-text-secondary)]">Araç konumu; yaklaşık</span>
                )}
              </InfoTile>
              <InfoTile label="Kaynak">
                {SOURCE_LABELS[det.source_type] ?? det.source_type}
                <span className="block truncate text-xs font-normal text-[var(--rg-text-secondary)]" title={det.source_name}>
                  {det.source_name}
                </span>
              </InfoTile>
              <InfoTile label="Takip kimliği">{det.track_id !== null ? `#${det.track_id}` : "Tekil görsel"}</InfoTile>
            </div>
          </Card>

          <Card>
            <CardHeader>
              <div>
                <CardTitle>Bakım Durumu</CardTitle>
                <CardDescription>Her değişiklik geçmişe kaydedilir</CardDescription>
              </div>
            </CardHeader>
            <div className="flex flex-wrap gap-2">
              {STATUS_ACTIONS.filter((a) => a.status !== det.status).map((a) => (
                <Button
                  key={a.status}
                  size="sm"
                  variant={a.variant}
                  icon={<a.icon className="h-3.5 w-3.5" aria-hidden="true" />}
                  onClick={() => setPendingStatus(a.status)}
                >
                  {a.label}
                </Button>
              ))}
            </div>
            {statusMutation.isError && (
              <p role="alert" className="mt-2 text-xs text-[#DC2626]">{statusMutation.error.message}</p>
            )}
          </Card>
        </div>
      </div>

      <div className="grid gap-6 lg:grid-cols-2">
        <Card>
          <CardHeader>
            <div>
              <CardTitle>Öncelik Puanı Açıklaması</CardTitle>
              <CardDescription>Güven skoru önceliğe dahil edilmez</CardDescription>
            </div>
          </CardHeader>
          <PriorityExplanation det={det} />
        </Card>

        <Card>
          <CardHeader>
            <div>
              <CardTitle>Durum Geçmişi ve Notlar</CardTitle>
              <CardDescription>Tespit yaşam döngüsü kayıtları</CardDescription>
            </div>
          </CardHeader>
          <form
            className="mb-4 flex gap-2"
            onSubmit={(e) => {
              e.preventDefault();
              if (note.trim()) noteMutation.mutate(note.trim());
            }}
          >
            <label htmlFor="det-note" className="sr-only">İnceleme notu</label>
            <input
              id="det-note"
              value={note}
              maxLength={2000}
              onChange={(e) => setNote(e.target.value)}
              placeholder="İnceleme notu ekleyin..."
              className="h-9 flex-1 rounded-lg border border-[var(--rg-border)] px-3 text-sm outline-none focus:border-[var(--rg-blue)] focus:ring-2 focus:ring-blue-500/20"
            />
            <Button
              type="submit"
              size="sm"
              disabled={!note.trim()}
              loading={noteMutation.isPending}
              icon={<MessageSquarePlus className="h-3.5 w-3.5" aria-hidden="true" />}
            >
              Ekle
            </Button>
          </form>
          {noteMutation.isError && (
            <p role="alert" className="mb-2 text-xs text-[#DC2626]">{noteMutation.error.message}</p>
          )}
          <ol className="space-y-2.5 text-xs">
            {[...det.status_history].reverse().map((h) => (
              <li key={h.id} className="rounded-lg border border-[var(--rg-border)] bg-[var(--rg-bg)] p-3">
                <div className="flex items-center justify-between gap-2 font-semibold text-[var(--rg-text-primary)]">
                  <span>
                    {h.entry_type === "REVIEW_NOTE"
                      ? "İnceleme notu"
                      : h.old_status
                        ? `${STATUS_LABELS[h.old_status as DetectionStatusValue] ?? h.old_status} → ${STATUS_LABELS[h.new_status as DetectionStatusValue] ?? h.new_status}`
                        : `Kayıt oluşturuldu (${STATUS_LABELS[h.new_status as DetectionStatusValue] ?? h.new_status})`}
                  </span>
                  <span className="font-normal whitespace-nowrap text-[var(--rg-text-secondary)]">
                    {formatDateTime(h.changed_at)}
                  </span>
                </div>
                {h.description && <p className="mt-1 text-[var(--rg-text-secondary)]">{h.description}</p>}
              </li>
            ))}
          </ol>
        </Card>
      </div>

      <WorkOrderCard det={det} />

      <NearbyDetections det={det} />

      <ConfirmDialog
        open={pendingStatus !== null}
        title="Durum değiştirilsin mi?"
        description={
          pendingStatus
            ? `Tespit #${det.id} durumu "${STATUS_LABELS[det.status]}" → "${STATUS_LABELS[pendingStatus]}" olarak güncellenecek ve geçmişe kaydedilecek.`
            : ""
        }
        confirmLabel="Güncelle"
        danger={pendingStatus === "INVALID"}
        loading={statusMutation.isPending}
        onCancel={() => setPendingStatus(null)}
        onConfirm={() => {
          if (pendingStatus) statusMutation.mutate(pendingStatus);
        }}
      />
    </div>
  );
}

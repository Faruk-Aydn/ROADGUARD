import { useState } from "react";
import { Link, useParams } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { ArrowLeft } from "lucide-react";

import { ErrorState } from "../../components/feedback/ErrorState";
import { LoadingState } from "../../components/feedback/LoadingState";
import { PriorityBadge, StatusBadge } from "../../components/ui/Badge";
import { Button } from "../../components/ui/Button";
import { Card, CardDescription, CardHeader, CardTitle } from "../../components/ui/Card";
import { buildEvidenceUrl, getDetectionDetail } from "../../services/apiClient";
import type { EvidenceVariant } from "../../types/analysis";

export function DetectionDetailPage() {
  const { detectionId = "" } = useParams<{ detectionId: string }>();
  const [variant, setVariant] = useState<EvidenceVariant>("annotated");

  const detailQuery = useQuery({
    queryKey: ["detections", "detail", detectionId],
    queryFn: () => getDetectionDetail(detectionId),
    enabled: Boolean(detectionId),
    retry: false,
  });

  if (detailQuery.isLoading) {
    return <LoadingState message="Tespit detayı yükleniyor..." />;
  }

  if (detailQuery.isError) {
    return (
      <div className="space-y-4">
        <Link
          to="/live-analysis"
          className="inline-flex items-center gap-1.5 text-xs font-medium text-[var(--rg-blue)] hover:underline"
        >
          <ArrowLeft className="h-3.5 w-3.5" aria-hidden="true" />
          Analizlere Dön
        </Link>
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

  const backTarget = det.session_id ? `/live-analysis/${det.session_id}` : "/live-analysis";

  return (
    <div className="space-y-6">
      <Link
        to={backTarget}
        className="inline-flex items-center gap-1.5 text-xs font-medium text-[var(--rg-blue)] hover:underline"
      >
        <ArrowLeft className="h-3.5 w-3.5" aria-hidden="true" />
        Analiz Detayına Dön
      </Link>

      <Card>
        <CardHeader>
          <div>
            <CardTitle>
              Tespit #{det.id} — {det.damage_type} ({det.raw_class_name})
            </CardTitle>
            <CardDescription>
              Event Key: {det.event_key} • Kaynak: {det.source_type} ({det.source_name})
            </CardDescription>
          </div>
          <div className="flex items-center gap-2">
            <PriorityBadge priority={det.priority_level} />
            <StatusBadge status={det.status} />
          </div>
        </CardHeader>

        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <div className="rounded-lg border border-[var(--rg-border)] bg-[var(--rg-bg)] p-3">
            <p className="text-xs text-[var(--rg-text-secondary)]">Model Güveni</p>
            <p className="mt-1 text-base font-bold text-[var(--rg-text-primary)]">
              {(det.confidence * 100).toFixed(1)}%
            </p>
          </div>
          <div className="rounded-lg border border-[var(--rg-border)] bg-[var(--rg-bg)] p-3">
            <p className="text-xs text-[var(--rg-text-secondary)]">Öncelik Karar Destek Puanı</p>
            <p className="mt-1 text-base font-bold text-[var(--rg-text-primary)]">
              {det.priority_score.toFixed(2)} / 100
            </p>
          </div>
          <div className="rounded-lg border border-[var(--rg-border)] bg-[var(--rg-bg)] p-3">
            <p className="text-xs text-[var(--rg-text-secondary)]">Bounding Box</p>
            <p className="mt-1 text-sm font-semibold text-[var(--rg-text-primary)]">
              ({det.bbox.x}, {det.bbox.y}) • {det.bbox.width}×{det.bbox.height}
            </p>
          </div>
          <div className="rounded-lg border border-[var(--rg-border)] bg-[var(--rg-bg)] p-3">
            <p className="text-xs text-[var(--rg-text-secondary)]">Track ID</p>
            <p className="mt-1 text-base font-bold text-[var(--rg-text-primary)]">
              {det.track_id !== null ? `#${det.track_id}` : "— (Tekil Görsel)"}
            </p>
          </div>
        </div>
      </Card>

      {det.evidence && (
        <Card>
          <CardHeader>
            <div>
              <CardTitle>Kanıt Görselleri</CardTitle>
              <CardDescription>Yetkili oturum ile sunulan JPEG kanıt dosyaları</CardDescription>
            </div>
            <div className="flex flex-wrap gap-1.5">
              {(["annotated", "original", "thumbnail"] as const).map((v) => (
                <Button
                  key={v}
                  size="sm"
                  variant={variant === v ? "primary" : "secondary"}
                  onClick={() => setVariant(v)}
                >
                  {v === "annotated" ? "İşaretli" : v === "original" ? "Orijinal" : "Küçük Resim"}
                </Button>
              ))}
            </div>
          </CardHeader>
          <div className="overflow-hidden rounded-lg border border-[var(--rg-border)] bg-slate-950/5 p-2 text-center">
            <img
              src={buildEvidenceUrl(det.evidence.id, variant)}
              alt={`Tespit #${det.id} ${variant}`}
              className="mx-auto max-h-[460px] rounded object-contain"
            />
          </div>
        </Card>
      )}

      <div className="grid gap-6 lg:grid-cols-2">
        <Card>
          <CardHeader>
            <div>
              <CardTitle>Öncelik Puanı Açıklaması</CardTitle>
              <CardDescription>config/priority.yaml bileşen kırılımı</CardDescription>
            </div>
          </CardHeader>
          <pre className="overflow-x-auto rounded-lg border border-[var(--rg-border)] bg-[var(--rg-bg)] p-3 text-xs text-[var(--rg-text-primary)]">
            {JSON.stringify(det.priority_breakdown, null, 2)}
          </pre>
        </Card>

        <Card>
          <CardHeader>
            <div>
              <CardTitle>Durum Geçmişi</CardTitle>
              <CardDescription>Tespit yaşam döngüsü kayıtları</CardDescription>
            </div>
          </CardHeader>
          <ul className="space-y-2.5 text-xs">
            {det.status_history.map((hist) => (
              <li
                key={hist.id}
                className="rounded-lg border border-[var(--rg-border)] bg-[var(--rg-bg)] p-3"
              >
                <div className="flex items-center justify-between font-semibold text-[var(--rg-text-primary)]">
                  <span>
                    {hist.entry_type} → {hist.new_status}
                  </span>
                  <span className="font-normal text-[var(--rg-text-secondary)]">
                    {hist.changed_at}
                  </span>
                </div>
                {hist.description && (
                  <p className="mt-1 text-[var(--rg-text-secondary)]">{hist.description}</p>
                )}
              </li>
            ))}
          </ul>
        </Card>
      </div>
    </div>
  );
}

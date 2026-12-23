import { useState } from "react";
import { Link, useParams } from "react-router-dom";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowLeft, Eye, RefreshCw, XCircle } from "lucide-react";

import { EmptyState } from "../../components/feedback/EmptyState";
import { ErrorState } from "../../components/feedback/ErrorState";
import { LoadingState } from "../../components/feedback/LoadingState";
import { PriorityBadge, ReplayBadge, StatusBadge } from "../../components/ui/Badge";
import { Button } from "../../components/ui/Button";
import { Card, CardDescription, CardHeader, CardTitle } from "../../components/ui/Card";
import {
  buildEvidenceUrl,
  cancelAnalysis,
  getAnalysis,
  getAnalysisResults,
} from "../../services/apiClient";
import {
  isTerminalAnalysisStatus,
  type DetectionListItem,
  type EvidenceVariant,
} from "../../types/analysis";
import { DAMAGE_TYPE_LABELS, RAW_CLASS_LABELS } from "../../lib/format";
import { AnalysisStatusBadge } from "./AnalysisStatusBadge";
import { LiveVideoPanel } from "./LiveVideoPanel";
import { RecordingsPanel } from "./RecordingsPanel";

function EvidencePreviewPanel({ detections }: { detections: DetectionListItem[] }) {
  const withEvidence = detections.filter((d) => d.evidence !== null);
  const [selectedId, setSelectedId] = useState<number | null>(withEvidence[0]?.id ?? null);
  const [variant, setVariant] = useState<EvidenceVariant>("annotated");

  if (withEvidence.length === 0) {
    return null;
  }

  const activeDet =
    withEvidence.find((d) => d.id === selectedId) ?? withEvidence[0];
  if (!activeDet?.evidence) return null;

  return (
    <Card>
      <CardHeader>
        <div>
          <CardTitle>Kanıt Görseli Önizleme</CardTitle>
          <CardDescription>
            Tespit #{activeDet.id} ({RAW_CLASS_LABELS[activeDet.raw_class_name] ?? activeDet.raw_class_name}) için yetkili API üzerinden sunulan
            kanıt varyantları
          </CardDescription>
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

      <div className="space-y-3">
        {withEvidence.length > 1 && (
          <div className="flex flex-wrap gap-2">
            {withEvidence.map((det) => (
              <button
                key={det.id}
                type="button"
                onClick={() => setSelectedId(det.id)}
                className={[
                  "rounded-md border px-2.5 py-1 text-xs font-medium",
                  det.id === activeDet.id
                    ? "border-[var(--rg-blue)] bg-blue-50 text-[var(--rg-blue)]"
                    : "border-[var(--rg-border)] bg-white text-[var(--rg-text-secondary)]",
                ].join(" ")}
              >
                Tespit #{det.id} • {DAMAGE_TYPE_LABELS[det.damage_type] ?? det.damage_type}
              </button>
            ))}
          </div>
        )}

        <div className="overflow-hidden rounded-lg border border-[var(--rg-border)] bg-slate-950/5 p-2 text-center">
          <img
            src={buildEvidenceUrl(activeDet.evidence.id, variant)}
            alt={`Tespit #${activeDet.id} ${variant} kanıt görseli`}
            className="mx-auto max-h-[420px] rounded object-contain"
          />
        </div>
      </div>
    </Card>
  );
}

export function AnalysisDetailPage() {
  const { sessionId = "" } = useParams<{ sessionId: string }>();
  const queryClient = useQueryClient();

  const sessionQuery = useQuery({
    queryKey: ["analyses", "detail", sessionId],
    queryFn: () => getAnalysis(sessionId),
    enabled: Boolean(sessionId),
    retry: false,
    refetchInterval: (query) =>
      isTerminalAnalysisStatus(query.state.data?.status) ? false : 2000,
  });

  const session = sessionQuery.data;

  const resultsQuery = useQuery({
    queryKey: ["analyses", "results", sessionId],
    queryFn: () => getAnalysisResults(sessionId),
    enabled: Boolean(session && session.status === "COMPLETED"),
    retry: false,
  });

  const cancelMutation = useMutation({
    mutationFn: () => cancelAnalysis(sessionId),
    onSuccess: (updated) => {
      queryClient.setQueryData(["analyses", "detail", sessionId], updated);
      void queryClient.invalidateQueries({ queryKey: ["analyses"] });
    },
  });

  if (sessionQuery.isLoading) {
    return <LoadingState message="Analiz oturumu yükleniyor..." />;
  }

  if (sessionQuery.isError) {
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
          title="Analiz Durumu Alınamadı"
          message={sessionQuery.error.message}
          onRetry={() => void sessionQuery.refetch()}
        />
      </div>
    );
  }

  if (!session) {
    return null;
  }

  const showLive = !isTerminalAnalysisStatus(session.status) && session.source_type !== "IMAGE";

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <Link
          to="/live-analysis"
          className="inline-flex items-center gap-1.5 text-xs font-medium text-[var(--rg-blue)] hover:underline"
        >
          <ArrowLeft className="h-3.5 w-3.5" aria-hidden="true" />
          Analiz Geçmişine Dön
        </Link>

        <div className="flex items-center gap-2">
          <Button
            variant="secondary"
            size="sm"
            loading={sessionQuery.isFetching}
            icon={<RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />}
            onClick={() => void sessionQuery.refetch()}
          >
            Yenile
          </Button>
          {session.cancellable && !showLive && (
            <Button
              variant="danger"
              size="sm"
              loading={cancelMutation.isPending}
              disabled={session.cancel_requested}
              icon={<XCircle className="h-3.5 w-3.5" aria-hidden="true" />}
              onClick={() => cancelMutation.mutate()}
            >
              {session.cancel_requested ? "İptal İsteği Gönderildi" : "Analizi İptal Et"}
            </Button>
          )}
        </div>
      </div>

      {showLive && <LiveVideoPanel session={session} />}

      {session.source_type === "CAMERA" && (
        <RecordingsPanel sessionId={session.id} live={showLive} />
      )}

      <Card>
        <CardHeader>
          <div>
            <CardTitle className="flex items-center gap-2">
              Analiz #{session.id} — {session.source_name}
              {session.realtime_replay && <ReplayBadge />}
            </CardTitle>
            <CardDescription>
              Kaynak Türü: {session.source_type} • Güven Eşiği: {session.confidence_threshold}
            </CardDescription>
          </div>
          <AnalysisStatusBadge status={session.status} />
        </CardHeader>

        <div className="space-y-4">
          {!isTerminalAnalysisStatus(session.status) && (
            <div className="rounded-lg border border-blue-200 bg-blue-50/70 p-4">
              <div className="flex items-center justify-between text-xs font-medium text-[var(--rg-text-primary)]">
                <span>
                  {session.status === "QUEUED"
                    ? "Worker kuyruğunda sıra bekliyor..."
                    : "Görüntü/video işleniyor..."}
                </span>
                <span>
                  {session.progress_percent !== null
                    ? `%${session.progress_percent.toFixed(0)}`
                    : "İlerleme yüzdesi belirsiz (toplam kare henüz bilinmiyor)"}
                </span>
              </div>
              {session.progress_percent !== null && (
                <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-blue-200">
                  <div
                    className="h-full bg-[var(--rg-blue)] transition-all"
                    style={{ width: `${Math.min(100, Math.max(0, session.progress_percent))}%` }}
                  />
                </div>
              )}
            </div>
          )}

          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
            <div className="rounded-lg border border-[var(--rg-border)] bg-[var(--rg-bg)] p-3">
              <p className="text-xs text-[var(--rg-text-secondary)]">İşlenen Kare</p>
              <p className="mt-1 text-base font-bold text-[var(--rg-text-primary)]">
                {session.total_frames !== null
                  ? `${session.frames_processed} / ${session.total_frames}`
                  : `${session.frames_processed}`}
              </p>
            </div>
            <div className="rounded-lg border border-[var(--rg-border)] bg-[var(--rg-bg)] p-3">
              <p className="text-xs text-[var(--rg-text-secondary)]">Tespit Sayısı</p>
              <p className="mt-1 text-base font-bold text-[var(--rg-text-primary)]">
                {session.detection_count}
              </p>
            </div>
            <div className="rounded-lg border border-[var(--rg-border)] bg-[var(--rg-bg)] p-3">
              <p className="text-xs text-[var(--rg-text-secondary)]">Ölçülen FPS</p>
              <p className="mt-1 text-base font-bold text-[var(--rg-text-primary)]">
                {session.avg_fps !== null ? session.avg_fps.toFixed(2) : "—"}
              </p>
            </div>
            <div className="rounded-lg border border-[var(--rg-border)] bg-[var(--rg-bg)] p-3">
              <p className="text-xs text-[var(--rg-text-secondary)]">Ort. Inference Gecikmesi</p>
              <p className="mt-1 text-base font-bold text-[var(--rg-text-primary)]">
                {session.avg_latency_ms !== null ? `${session.avg_latency_ms.toFixed(1)} ms` : "—"}
              </p>
            </div>
          </div>

          {session.error_message && (
            <div
              role="alert"
              className="rounded-lg border border-red-200 bg-red-50 px-3.5 py-2.5 text-xs font-medium text-[#DC2626]"
            >
              Hata: {session.error_message}
            </div>
          )}

          {cancelMutation.isError && (
            <div
              role="alert"
              className="rounded-lg border border-red-200 bg-red-50 px-3.5 py-2.5 text-xs font-medium text-[#DC2626]"
            >
              İptal işlemi başarısız: {cancelMutation.error.message}
            </div>
          )}
        </div>
      </Card>

      {session.status === "COMPLETED" && (
        <>
          {resultsQuery.isLoading && <LoadingState message="Analiz sonuçları yükleniyor..." />}
          {resultsQuery.isError && (
            <ErrorState
              title="Sonuçlar Yüklenemedi"
              message={resultsQuery.error.message}
              onRetry={() => void resultsQuery.refetch()}
            />
          )}

          {resultsQuery.data && (
            <>
              <Card>
                <CardHeader>
                  <div>
                    <CardTitle>Analiz Sonuçları ve Dağılım</CardTitle>
                    <CardDescription>
                      Toplam {resultsQuery.data.total} tespit • GPS konumu MVP kapsamı dışında
                      olduğundan harita işareti üretilmemiştir
                    </CardDescription>
                  </div>
                </CardHeader>

                <div className="mb-4 grid gap-3 sm:grid-cols-2">
                  <div className="rounded-lg border border-[var(--rg-border)] bg-[var(--rg-bg)] p-3">
                    <p className="text-xs font-medium text-[var(--rg-text-secondary)]">
                      Hasar Türüne Göre Dağılım
                    </p>
                    <div className="mt-2 flex flex-wrap gap-3 text-xs font-semibold text-[var(--rg-text-primary)]">
                      <span>POTHOLE: {resultsQuery.data.by_damage_type.POTHOLE ?? 0}</span>
                      <span>CRACK: {resultsQuery.data.by_damage_type.CRACK ?? 0}</span>
                    </div>
                  </div>
                  <div className="rounded-lg border border-[var(--rg-border)] bg-[var(--rg-bg)] p-3">
                    <p className="text-xs font-medium text-[var(--rg-text-secondary)]">
                      Öncelik Seviyesi Dağılımı
                    </p>
                    <div className="mt-2 flex flex-wrap gap-3 text-xs font-semibold text-[var(--rg-text-primary)]">
                      <span>KRİTİK: {resultsQuery.data.by_priority_level.CRITICAL ?? 0}</span>
                      <span>YÜKSEK: {resultsQuery.data.by_priority_level.HIGH ?? 0}</span>
                      <span>ORTA: {resultsQuery.data.by_priority_level.MEDIUM ?? 0}</span>
                      <span>DÜŞÜK: {resultsQuery.data.by_priority_level.LOW ?? 0}</span>
                    </div>
                  </div>
                </div>

                {resultsQuery.data.items.length === 0 ? (
                  <EmptyState
                    title="Hasar tespit edilmedi"
                    description="Analiz tamamlandı ancak seçilen güven eşiği üzerinde bir yol hasarı bulunmadı."
                  />
                ) : (
                  <div className="relative overflow-x-auto">
                    <table className="w-full min-w-[700px] text-left text-sm">
                      <thead>
                        <tr className="border-b border-[var(--rg-border)] text-xs font-semibold text-[var(--rg-text-secondary)]">
                          <th className="py-2 pr-3">Tespit</th>
                          <th className="py-2 pr-3">Sınıf</th>
                          <th className="py-2 pr-3">Track</th>
                          <th className="py-2 pr-3">Güven</th>
                          <th className="py-2 pr-3">Öncelik</th>
                          <th className="py-2 pr-3">Durum</th>
                          <th className="py-2 text-right">Detay</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[var(--rg-border)]">
                        {resultsQuery.data.items.map((det) => (
                          <tr key={det.id} className="hover:bg-slate-50/70">
                            <td className="py-2.5 pr-3 font-medium text-[var(--rg-text-primary)]">
                              #{det.id}
                            </td>
                            <td className="py-2.5 pr-3">
                              <span className="font-medium text-[var(--rg-text-primary)]">
                                {DAMAGE_TYPE_LABELS[det.damage_type] ?? det.damage_type}
                              </span>{" "}
                              <span className="text-xs text-[var(--rg-text-secondary)]">
                                ({RAW_CLASS_LABELS[det.raw_class_name] ?? det.raw_class_name})
                              </span>
                            </td>
                            <td className="py-2.5 pr-3 text-xs text-[var(--rg-text-secondary)]">
                              {det.track_id !== null ? `#${det.track_id}` : "—"}
                            </td>
                            <td className="py-2.5 pr-3 text-xs font-medium">
                              {(det.confidence * 100).toFixed(0)}%
                            </td>
                            <td className="py-2.5 pr-3">
                              <div className="flex items-center gap-2">
                                <PriorityBadge priority={det.priority_level} />
                                <span className="text-xs text-[var(--rg-text-secondary)]">
                                  {det.priority_score.toFixed(1)}
                                </span>
                              </div>
                            </td>
                            <td className="py-2.5 pr-3">
                              <StatusBadge status={det.status} />
                            </td>
                            <td className="py-2.5 text-right">
                              <Link
                                to={`/detections/${det.id}`}
                                className="inline-flex items-center gap-1 text-xs font-medium text-[var(--rg-blue)] hover:underline"
                              >
                                <Eye className="h-3.5 w-3.5" aria-hidden="true" />
                                <span>İncele</span>
                              </Link>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </Card>

              <EvidencePreviewPanel detections={resultsQuery.data.items} />
            </>
          )}
        </>
      )}
    </div>
  );
}

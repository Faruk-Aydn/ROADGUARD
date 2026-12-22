import { useQuery } from "@tanstack/react-query";
import { AlertTriangle, CheckCircle2, Cpu, Gauge, RefreshCw, ShieldAlert, Timer } from "lucide-react";
import type { ReactNode } from "react";

import { StatCard } from "../../components/data/StatCard";
import { EmptyState } from "../../components/feedback/EmptyState";
import { ErrorState } from "../../components/feedback/ErrorState";
import { LoadingState } from "../../components/feedback/LoadingState";
import { Button } from "../../components/ui/Button";
import { Card, CardDescription, CardHeader, CardTitle } from "../../components/ui/Card";
import { DAMAGE_TYPE_LABELS, RAW_CLASS_LABELS, formatDateTime } from "../../lib/format";
import { getModelInfo, getSystemHealth } from "../../services/apiClient";

const WORKER_LABELS: Record<string, string> = {
  online: "Çevrimiçi",
  stale: "Yanıt vermiyor",
  offline: "Çevrimdışı",
};

function Row({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="flex flex-wrap justify-between gap-2 py-2.5 text-sm">
      <dt className="text-[var(--rg-text-secondary)]">{label}</dt>
      <dd className="font-medium text-[var(--rg-text-primary)]">{children}</dd>
    </div>
  );
}

export function SystemPage() {
  const modelQuery = useQuery({ queryKey: ["system", "model"], queryFn: getModelInfo, retry: false });
  const healthQuery = useQuery({
    queryKey: ["system", "health"],
    queryFn: getSystemHealth,
    refetchInterval: 15_000,
    retry: false,
  });

  if (modelQuery.isLoading) return <LoadingState message="Model bilgisi yükleniyor..." />;
  if (modelQuery.isError) {
    return (
      <ErrorState
        title="Model bilgisi alınamadı"
        message={modelQuery.error.message}
        onRetry={() => void modelQuery.refetch()}
      />
    );
  }
  const m = modelQuery.data;
  if (!m) return null;
  const worker = healthQuery.data?.worker;

  return (
    <div className="space-y-6">
      {!m.weights_present && (
        <div role="alert" className="flex items-start gap-3 rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-[#991B1B]">
          <ShieldAlert className="mt-0.5 h-5 w-5 shrink-0" aria-hidden="true" />
          Model ağırlık dosyası bulunamadı. Sistem bu durumda tespit üretmez.
        </div>
      )}

      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard
          label="Model durumu"
          value={m.weights_present ? (m.sha256_verified ? "Doğrulandı" : "Doğrulanmadı") : "Yok"}
          icon={m.sha256_verified ? CheckCircle2 : AlertTriangle}
          accent={m.sha256_verified ? "#16A34A" : "#D97706"}
          hint="SHA256 ağırlık bütünlüğü"
        />
        <StatCard
          label="Görüntü işleme worker"
          value={worker ? WORKER_LABELS[worker.status] : "—"}
          icon={Cpu}
          accent={worker?.status === "online" ? "#16A34A" : "#DC2626"}
          hint={m.worker_device ? `Cihaz: ${m.worker_device}` : `Tercih: ${m.device_preference}`}
        />
        <StatCard
          label="Ortalama FPS"
          value={m.avg_fps !== null ? m.avg_fps.toFixed(1) : "—"}
          icon={Gauge}
          hint={m.measured_sessions ? `${m.measured_sessions} video analizinden ölçüldü` : "Henüz ölçüm yok"}
        />
        <StatCard
          label="Ortalama gecikme"
          value={m.avg_latency_ms !== null ? `${m.avg_latency_ms.toFixed(0)} ms` : "—"}
          icon={Timer}
          hint="Kare başına ölçülen süre"
        />
      </div>

      <div className="grid gap-6 lg:grid-cols-2">
        <Card>
          <CardHeader>
            <div>
              <CardTitle>Model</CardTitle>
              <CardDescription>Çalışma zamanında yüklenen YOLO ağırlığı</CardDescription>
            </div>
          </CardHeader>
          <dl className="divide-y divide-[var(--rg-border)]">
            <Row label="Model kimliği">{m.model_id ?? "—"}</Row>
            <Row label="Ağırlık dosyası">{m.weights_file}</Row>
            <Row label="Boyut">
              {m.weights_size_bytes ? `${(m.weights_size_bytes / 1024 / 1024).toFixed(1)} MB` : "—"}
            </Row>
            <Row label="SHA256">
              <code className="text-xs" title={m.weights_sha256 ?? ""}>
                {m.weights_sha256 ? `${m.weights_sha256.slice(0, 16)}…` : "—"}
              </code>
            </Row>
            <Row label="Varsayılan güven eşiği">{m.default_confidence_threshold}</Row>
          </dl>
        </Card>

        <Card>
          <CardHeader>
            <div>
              <CardTitle>Sınıf Eşlemesi</CardTitle>
              <CardDescription>Model çıktısı → RoadGuard hasar türü</CardDescription>
            </div>
          </CardHeader>
          <table className="w-full text-left text-sm">
            <thead className="text-xs text-[var(--rg-text-secondary)]">
              <tr>
                <th scope="col" className="pb-2 font-semibold">Model sınıfı</th>
                <th scope="col" className="pb-2 font-semibold">RDD kodu</th>
                <th scope="col" className="pb-2 font-semibold">Hasar türü</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--rg-border)]">
              {m.classes.map((c) => (
                <tr key={c.raw_class_name}>
                  <td className="py-2">{RAW_CLASS_LABELS[c.raw_class_name] ?? c.raw_class_name}</td>
                  <td className="py-2 text-[var(--rg-text-secondary)]">{c.rdd_code ?? "—"}</td>
                  <td className="py-2">{DAMAGE_TYPE_LABELS[c.damage_type] ?? c.damage_type}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Card>
      </div>

      {m.fusion_members.length > 0 && (
        <Card>
          <CardHeader>
            <div>
              <CardTitle>Model Birleştirme (Fusion)</CardTitle>
              <CardDescription>
                Her sınıf yalnızca güvenilen modelden alınır; worker bu yapılandırmayla çalışır
              </CardDescription>
            </div>
          </CardHeader>
          <table className="w-full text-left text-sm">
            <thead className="text-xs text-[var(--rg-text-secondary)]">
              <tr>
                <th scope="col" className="pb-2 font-semibold">Üye</th>
                <th scope="col" className="pb-2 font-semibold">Ağırlık</th>
                <th scope="col" className="pb-2 font-semibold">Sınıflar</th>
                <th scope="col" className="pb-2 font-semibold">Min. güven</th>
                <th scope="col" className="pb-2 font-semibold">Kullanım</th>
                <th scope="col" className="pb-2 font-semibold">Görsel TTA</th>
                <th scope="col" className="pb-2 font-semibold">Bütünlük</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--rg-border)]">
              {m.fusion_members.map((f) => (
                <tr key={f.name}>
                  <td className="py-2 font-medium">{f.name}</td>
                  <td className="py-2 text-xs">{f.weights_file}</td>
                  <td className="py-2 text-xs">
                    {f.use_classes.map((c) => RAW_CLASS_LABELS[c] ?? c).join(", ")}
                  </td>
                  <td className="py-2 text-xs">{f.min_confidence ?? "oturum eşiği"}</td>
                  <td className="py-2 text-xs">{f.single_frame_only ? "Yalnız yüklenen görseller" : "Tüm kaynaklar"}</td>
                  <td className="py-2 text-xs">{f.tta ? "Açık (yüklenen görseller)" : "Kapalı"}</td>
                  <td className="py-2 text-xs">
                    {!f.weights_present ? (
                      <span className="text-[#DC2626]">Dosya yok</span>
                    ) : f.sha256_verified ? (
                      <span className="text-[#16A34A]">Doğrulandı</span>
                    ) : (
                      <span className="text-[#D97706]">Doğrulanmadı</span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </Card>
      )}

      {m.surface_gate && (
        <Card>
          <CardHeader>
            <div>
              <CardTitle>Yol Yüzeyi Kapısı</CardTitle>
              <CardDescription>
                Araç parke taşı yoldayken çatlak uyarıları susturulur; çukur uyarıları her zaman açıktır
              </CardDescription>
            </div>
          </CardHeader>
          <dl className="grid gap-3 text-sm sm:grid-cols-2">
            <div>
              <dt className="text-xs text-[var(--rg-text-secondary)]">Susturulan sınıflar</dt>
              <dd>
                {m.surface_gate.suppress_classes.map((c) => RAW_CLASS_LABELS[c] ?? c).join(", ")}
              </dd>
            </div>
            <div>
              <dt className="text-xs text-[var(--rg-text-secondary)]">Karar</dt>
              <dd>
                {m.surface_gate.every_n_frames} karede bir yüzey sınıflandırılır; son{" "}
                {m.surface_gate.window} sonucun parke olasılığı ortalaması %
                {Math.round(m.surface_gate.min_probability * 100)} ve üstündeyse kapı devrededir
              </dd>
            </div>
            <div>
              <dt className="text-xs text-[var(--rg-text-secondary)]">Kapsam</dt>
              <dd>Canlı kamera ve video; yüklenen tekil görseller etkilenmez</dd>
            </div>
            <div>
              <dt className="text-xs text-[var(--rg-text-secondary)]">Sınıflandırıcı</dt>
              <dd className="text-xs">
                {m.surface_gate.weights_file} ·{" "}
                {!m.surface_gate.weights_present ? (
                  <span className="text-[#DC2626]">Dosya yok</span>
                ) : m.surface_gate.sha256_verified ? (
                  <span className="text-[#16A34A]">Doğrulandı</span>
                ) : (
                  <span className="text-[#D97706]">Doğrulanmadı</span>
                )}
              </dd>
            </div>
          </dl>
        </Card>
      )}

      <div className="grid gap-6 lg:grid-cols-2">
        <Card>
          <CardHeader>
            <div>
              <CardTitle>Altyapı</CardTitle>
              <CardDescription>15 saniyede bir yenilenir</CardDescription>
            </div>
            <Button
              variant="secondary"
              size="sm"
              loading={healthQuery.isFetching}
              icon={<RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />}
              onClick={() => void healthQuery.refetch()}
            >
              Yenile
            </Button>
          </CardHeader>
          {healthQuery.isError ? (
            <p className="text-sm text-[#DC2626]">Backend servisine ulaşılamıyor.</p>
          ) : (
            <dl className="divide-y divide-[var(--rg-border)]">
              <Row label="Backend">
                {healthQuery.data ? `${healthQuery.data.service} v${healthQuery.data.version}` : "—"}
              </Row>
              <Row label="Veritabanı">
                {healthQuery.data?.database.status === "connected" ? "Bağlı" : "Erişilemiyor"}
              </Row>
              <Row label="Worker son sinyal">{formatDateTime(worker?.last_heartbeat_utc)}</Row>
              <Row label="Kuyrukta / işleniyor">
                {worker ? `${worker.queued_jobs} / ${worker.processing_jobs}` : "—"}
              </Row>
              <Row label="Son tamamlanan analiz">{formatDateTime(worker?.last_completed_at_utc)}</Row>
            </dl>
          )}
        </Card>

        <Card>
          <CardHeader>
            <div>
              <CardTitle>Son Hata Kayıtları</CardTitle>
              <CardDescription>Son 10 sistem hatası</CardDescription>
            </div>
          </CardHeader>
          {m.recent_errors.length === 0 ? (
            <EmptyState compact title="Hata kaydı yok" />
          ) : (
            <ul className="space-y-2 text-xs">
              {m.recent_errors.map((e) => (
                <li key={e.id} className="rounded-lg border border-[var(--rg-border)] bg-[var(--rg-bg)] p-3">
                  <div className="flex justify-between font-semibold">
                    <span>{e.component} · {e.level}</span>
                    <span className="font-normal text-[var(--rg-text-secondary)]">{formatDateTime(e.created_at)}</span>
                  </div>
                  <p className="mt-1 break-words text-[var(--rg-text-secondary)]">{e.message}</p>
                </li>
              ))}
            </ul>
          )}
        </Card>
      </div>
    </div>
  );
}

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { MapPin, Pause, Play, Radio, Square, WifiOff } from "lucide-react";
import { useEffect, useState } from "react";

import { ReplayBadge } from "../../components/ui/Badge";
import { Button } from "../../components/ui/Button";
import { Card, CardDescription, CardHeader, CardTitle } from "../../components/ui/Card";
import { RAW_CLASS_LABELS, formatDateTime, formatPercent } from "../../lib/format";
import {
  buildStreamUrl,
  cancelAnalysis,
  getGpsStatus,
  getLiveStatus,
  pauseAnalysis,
  resumeAnalysis,
} from "../../services/apiClient";
import type { AnalysisSessionItem } from "../../types/analysis";

type ConnectionState = "connecting" | "live" | "lost";

function Metric({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-lg border border-[var(--rg-border)] bg-[var(--rg-bg)] p-3">
      <p className="text-xs text-[var(--rg-text-secondary)]">{label}</p>
      <p className="mt-1 text-lg font-bold tabular-nums text-[var(--rg-text-primary)]">{value}</p>
    </div>
  );
}

/** Phone GPS feed health during an in-vehicle session (fixes pushed by GPSLogger). */
export function GpsStatusCard() {
  const query = useQuery({ queryKey: ["gps", "status"], queryFn: getGpsStatus, refetchInterval: 2000, retry: false });
  const s = query.data;
  let tone = "text-[var(--rg-text-secondary)]";
  let text = "GPS durumu alınamadı";
  if (s && !s.configured) {
    text = "Canlı GPS kapalı (.env: GPS_INGEST_TOKEN). Tespitler konumsuz kaydedilir.";
  } else if (s?.last_fix && s.age_s != null && s.age_s <= 10) {
    const f = s.last_fix;
    tone = "text-[#16A34A]";
    text = [
      `Canlı · ${s.age_s.toFixed(0)} sn önce`,
      f.accuracy_m != null ? `±${f.accuracy_m.toFixed(0)} m` : null,
      f.speed_mps != null ? `${(f.speed_mps * 3.6).toFixed(0)} km/sa` : null,
    ]
      .filter(Boolean)
      .join(" · ");
  } else if (s) {
    tone = "text-[#DC2626]";
    text = s.age_s != null
      ? `Sinyal yok: son konum ${Math.round(s.age_s)} sn önce. Telefonda GPSLogger açık mı?`
      : "Henüz konum gelmedi. Telefonda GPSLogger'ı başlatın.";
  }
  return (
    <Card>
      <CardHeader>
        <div>
          <CardTitle className="flex items-center gap-2">
            <MapPin className="h-4 w-4" aria-hidden="true" /> Telefon GPS
          </CardTitle>
          <CardDescription>Her tespite, tespit anındaki konum yazılır</CardDescription>
        </div>
      </CardHeader>
      <p className={`text-xs font-medium ${tone}`} data-testid="gps-status">{text}</p>
      {s?.last_fix && (
        <p className="mt-1 text-xs tabular-nums text-[var(--rg-text-secondary)]">
          {s.last_fix.latitude.toFixed(5)}, {s.last_fix.longitude.toFixed(5)} · son 1 dk: {s.fixes_last_minute} konum
        </p>
      )}
    </Card>
  );
}

/**
 * Shows the real annotated frames produced by the backend worker (MJPEG) together with
 * measured FPS/latency and live event counters. Nothing here is simulated client-side.
 */
export function LiveVideoPanel({ session }: { session: AnalysisSessionItem }) {
  const queryClient = useQueryClient();
  const [attempt, setAttempt] = useState(0);
  const [connection, setConnection] = useState<ConnectionState>("connecting");
  const isCamera = session.source_type === "CAMERA";
  const isDemo = session.source_type === "DEMO";
  const isReplay = Boolean(session.realtime_replay);
  // Camera and replay sessions keep what was detected when stopped; uploads are cancelled.
  const keepsOnStop = isCamera || isReplay;
  const processing = session.status === "PROCESSING";

  const liveQuery = useQuery({
    queryKey: ["analyses", "live", session.id],
    queryFn: () => getLiveStatus(session.id),
    refetchInterval: 1000,
    retry: false,
  });
  const live = liveQuery.data;

  // Reconnect the MJPEG <img> when the worker starts processing or after a drop.
  useEffect(() => {
    if (processing) setAttempt((n) => n + 1);
  }, [processing]);
  useEffect(() => {
    if (connection !== "lost" || !processing) return;
    const timer = window.setTimeout(() => {
      setConnection("connecting");
      setAttempt((n) => n + 1);
    }, 2000);
    return () => window.clearTimeout(timer);
  }, [connection, processing]);

  const refreshSession = (updated: AnalysisSessionItem) => {
    queryClient.setQueryData(["analyses", "detail", String(session.id)], updated);
    void queryClient.invalidateQueries({ queryKey: ["analyses", "detail", String(session.id)] });
    void queryClient.invalidateQueries({ queryKey: ["analyses", "live", session.id] });
  };

  const pauseMutation = useMutation({
    mutationFn: () => (session.pause_requested ? resumeAnalysis(session.id) : pauseAnalysis(session.id)),
    onSuccess: refreshSession,
  });
  const stopMutation = useMutation({ mutationFn: () => cancelAnalysis(session.id), onSuccess: refreshSession });

  const paused = Boolean(live?.paused || session.pause_requested);
  const counts = live?.events_by_class ?? {};
  const potholes = counts.pothole ?? 0;
  const cracks = Object.entries(counts)
    .filter(([name]) => name !== "pothole")
    .reduce((sum, [, n]) => sum + n, 0);

  return (
    <div className="grid gap-6 xl:grid-cols-[minmax(0,3fr)_minmax(0,1fr)]">
      <Card>
        <CardHeader>
          <div>
            <CardTitle className="flex items-center gap-2">
              {isReplay ? "Kayıttan Gerçek Zamanlı Oynatma" : "Canlı Görüntü"}
              {isReplay && <ReplayBadge />}
              {isDemo && (
                <span className="rounded bg-amber-100 px-2 py-0.5 text-xs font-bold text-amber-800">DEMO</span>
              )}
            </CardTitle>
            <CardDescription>
              Backend görüntü işleme hattından gelen işlenmiş kareler (bounding box, sınıf ve güven skoru)
            </CardDescription>
          </div>
          <div className="flex flex-wrap gap-2">
            <Button
              variant="secondary"
              size="sm"
              disabled={session.cancel_requested}
              loading={pauseMutation.isPending}
              icon={paused ? <Play className="h-3.5 w-3.5" aria-hidden="true" /> : <Pause className="h-3.5 w-3.5" aria-hidden="true" />}
              onClick={() => pauseMutation.mutate()}
            >
              {session.pause_requested ? "Devam Et" : "Duraklat"}
            </Button>
            <Button
              variant="danger"
              size="sm"
              disabled={session.cancel_requested}
              loading={stopMutation.isPending}
              icon={<Square className="h-3.5 w-3.5" aria-hidden="true" />}
              onClick={() => stopMutation.mutate()}
            >
              {session.cancel_requested ? "Durduruluyor..." : keepsOnStop ? "Durdur ve Kaydet" : "Durdur"}
            </Button>
          </div>
        </CardHeader>

        <div className="relative flex aspect-video items-center justify-center overflow-hidden rounded-lg bg-[#0B1424]">
          {processing ? (
            <img
              key={attempt}
              src={buildStreamUrl(session.id, attempt)}
              alt={`Analiz #${session.id} işlenmiş canlı görüntü`}
              className="h-full w-full object-contain"
              onLoad={() => setConnection("live")}
              onError={() => setConnection("lost")}
            />
          ) : (
            <p className="text-sm text-slate-300">
              {session.status === "QUEUED" ? "Worker kuyruğunda bekleniyor..." : "Görüntü akışı yok."}
            </p>
          )}

          <div className="absolute top-3 left-3 flex items-center gap-2">
            {processing && connection === "live" && !paused && !isReplay && (
              <span className="flex items-center gap-1.5 rounded bg-red-600 px-2 py-0.5 text-xs font-bold text-white">
                <Radio className="h-3 w-3" aria-hidden="true" /> CANLI
              </span>
            )}
            {processing && connection === "live" && !paused && isReplay && (
              <span className="flex items-center gap-1.5 rounded bg-violet-600 px-2 py-0.5 text-xs font-bold text-white">
                <Play className="h-3 w-3" aria-hidden="true" /> OYNATILIYOR · KAYIT TEKRARI
              </span>
            )}
            {paused && (
              <span className="rounded bg-amber-500 px-2 py-0.5 text-xs font-bold text-white">DURAKLATILDI</span>
            )}
            {processing && connection === "lost" && (
              <span className="flex items-center gap-1.5 rounded bg-slate-700 px-2 py-0.5 text-xs font-bold text-white">
                <WifiOff className="h-3 w-3" aria-hidden="true" /> Bağlantı koptu, yeniden bağlanılıyor
              </span>
            )}
          </div>
        </div>
        {liveQuery.isError && (
          <p role="alert" className="mt-2 text-xs text-[#DC2626]">Canlı metrikler alınamadı: {liveQuery.error.message}</p>
        )}
      </Card>

      <div className="space-y-4">
        <div className="grid grid-cols-2 gap-3">
          <Metric label="FPS (ölçülen)" value={live?.fps != null ? live.fps.toFixed(1) : "—"} />
          <Metric label="Çıkarım" value={live?.inference_ms != null ? `${live.inference_ms.toFixed(0)} ms` : "—"} />
          <Metric label="Çukur" value={String(potholes)} />
          <Metric label="Çatlak" value={String(cracks)} />
        </div>
        {isCamera && <GpsStatusCard />}
        <Card>
          <CardHeader>
            <div>
              <CardTitle>Son Olaylar</CardTitle>
              <CardDescription>Toplam {live?.events_total ?? 0} yeni olay</CardDescription>
            </div>
          </CardHeader>
          {live?.recent_events.length ? (
            <ul className="space-y-2 text-xs">
              {live.recent_events.map((e) => (
                <li key={e.event_key} className="flex justify-between rounded-md bg-[var(--rg-bg)] px-2.5 py-1.5">
                  <span className="font-semibold">{RAW_CLASS_LABELS[e.raw_class_name] ?? e.raw_class_name}</span>
                  <span className="text-[var(--rg-text-secondary)]">
                    {formatPercent(e.confidence, 0)} · {formatDateTime(e.detected_at_utc).split(" ").pop()}
                  </span>
                </li>
              ))}
            </ul>
          ) : (
            <p className="text-xs text-[var(--rg-text-secondary)]">Henüz olay yok.</p>
          )}
          {keepsOnStop && (
            <p className="mt-3 text-xs text-[var(--rg-text-secondary)]">
              Tespitler yaklaşık 15 saniyede bir veritabanına kaydedilir; "Durdur ve Kaydet" kalanları yazar.
            </p>
          )}
        </Card>
      </div>
    </div>
  );
}

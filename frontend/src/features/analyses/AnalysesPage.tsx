import { useState, type ChangeEvent, type FormEvent } from "react";
import { Link, useNavigate } from "react-router-dom";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowRight, FileImage, FileVideo, RefreshCw, UploadCloud, Video } from "lucide-react";

import { EmptyState } from "../../components/feedback/EmptyState";
import { ErrorState } from "../../components/feedback/ErrorState";
import { LoadingState } from "../../components/feedback/LoadingState";
import { Button } from "../../components/ui/Button";
import { Card, CardDescription, CardHeader, CardTitle } from "../../components/ui/Card";
import { createAnalysis, getModelInfo, listAnalyses, startLiveSession } from "../../services/apiClient";
import type { AnalysisSourceType, AnalysisStatusValue } from "../../types/analysis";
import { AnalysisStatusBadge } from "./AnalysisStatusBadge";

const IMAGE_LIMIT_MB = 20;
const VIDEO_LIMIT_MB = 250;
const ALLOWED_IMAGE_EXTS = [".jpg", ".jpeg", ".png", ".webp"];
const ALLOWED_VIDEO_EXTS = [".mp4", ".avi", ".mov", ".mkv"];
const PAGE_SIZE = 10;

function formatTimestamp(iso: string): string {
  try {
    return new Intl.DateTimeFormat("tr-TR", {
      dateStyle: "short",
      timeStyle: "short",
      timeZone: "Europe/Istanbul",
    }).format(new Date(iso));
  } catch {
    return iso;
  }
}

const STREAM_URL_KEY = "roadguard.streamUrl";
const DEFAULT_STREAM_URL = "http://192.168.43.1:8080/video";

function CameraStartCard() {
  const navigate = useNavigate();
  const [mode, setMode] = useState<"local" | "phone">(() =>
    localStorage.getItem(STREAM_URL_KEY) ? "phone" : "local",
  );
  const [streamUrl, setStreamUrl] = useState(() => localStorage.getItem(STREAM_URL_KEY) ?? DEFAULT_STREAM_URL);
  const [cameraIndex, setCameraIndex] = useState("0");
  const [cameraConfidence, setCameraConfidence] = useState("0.35");
  const startMutation = useMutation({
    mutationFn: () => {
      if (mode === "phone") localStorage.setItem(STREAM_URL_KEY, streamUrl.trim());
      return startLiveSession({
        cameraIndex: Number(cameraIndex),
        streamUrl: mode === "phone" ? streamUrl.trim() : null,
        confidenceThreshold: Number(cameraConfidence),
      });
    },
    onSuccess: (session) => navigate(`/live-analysis/${session.id}`),
  });

  return (
    <Card>
      <CardHeader>
        <div>
          <CardTitle>Kamera ile Canlı Analiz</CardTitle>
          <CardDescription>
            Bilgisayara bağlı kamera ya da araçta telefon kamerası (IP Webcam) kullanılır. İşlenmiş görüntü
            canlı gösterilir; telefon GPS'i açıksa her tespit konumuyla haritaya düşer.
          </CardDescription>
        </div>
      </CardHeader>
      <form
        className="flex flex-wrap items-end gap-3"
        onSubmit={(e) => {
          e.preventDefault();
          startMutation.mutate();
        }}
      >
        <div>
          <label htmlFor="camera-mode" className="mb-1 block text-xs font-medium text-[var(--rg-text-primary)]">
            Kaynak
          </label>
          <select
            id="camera-mode"
            value={mode}
            onChange={(e) => setMode(e.target.value as "local" | "phone")}
            className="h-10 rounded-lg border border-[var(--rg-border)] bg-white px-3 text-sm"
          >
            <option value="local">Bilgisayar kamerası</option>
            <option value="phone">Telefon kamerası (araç)</option>
          </select>
        </div>
        {mode === "local" ? (
          <div>
            <label htmlFor="camera-index" className="mb-1 block text-xs font-medium text-[var(--rg-text-primary)]">
              Kamera
            </label>
            <select
              id="camera-index"
              value={cameraIndex}
              onChange={(e) => setCameraIndex(e.target.value)}
              className="h-10 rounded-lg border border-[var(--rg-border)] bg-white px-3 text-sm"
            >
              {[0, 1, 2, 3].map((i) => (
                <option key={i} value={i}>Kamera {i}{i === 0 ? " (varsayılan)" : ""}</option>
              ))}
            </select>
          </div>
        ) : (
          <div className="min-w-[260px] flex-1">
            <label htmlFor="stream-url" className="mb-1 block text-xs font-medium text-[var(--rg-text-primary)]">
              Telefon akış adresi (yakında: http://…/video · uzakta: rtsp://100.x…)
            </label>
            <input
              id="stream-url"
              value={streamUrl}
              onChange={(e) => setStreamUrl(e.target.value)}
              placeholder={DEFAULT_STREAM_URL}
              className="h-10 w-full rounded-lg border border-[var(--rg-border)] bg-white px-3 text-sm"
            />
          </div>
        )}
        <div>
          <label htmlFor="camera-conf" className="mb-1 block text-xs font-medium text-[var(--rg-text-primary)]">
            Güven eşiği
          </label>
          <input
            id="camera-conf"
            type="number"
            min="0.05"
            max="1"
            step="0.05"
            value={cameraConfidence}
            onChange={(e) => setCameraConfidence(e.target.value)}
            className="h-10 w-28 rounded-lg border border-[var(--rg-border)] bg-white px-3 text-sm"
          />
        </div>
        <Button type="submit" loading={startMutation.isPending} icon={<Video className="h-4 w-4" aria-hidden="true" />}>
          Kamerayı Başlat
        </Button>
      </form>
      {startMutation.isError && (
        <p role="alert" className="mt-2 text-xs text-[#DC2626]">{startMutation.error.message}</p>
      )}
    </Card>
  );
}

export function AnalysesPage() {
  const navigate = useNavigate();
  const queryClient = useQueryClient();

  const [sourceType, setSourceType] = useState<"IMAGE" | "VIDEO">("IMAGE");
  const [isDemo, setIsDemo] = useState(false);
  const [gpsTrack, setGpsTrack] = useState<File | null>(null);
  const [videoStartedAt, setVideoStartedAt] = useState("");
  const [realtimeReplay, setRealtimeReplay] = useState(false);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [confidence, setConfidence] = useState<string>("0.35");
  const [latitude, setLatitude] = useState("");
  const [longitude, setLongitude] = useState("");
  const [uploadValidationError, setUploadValidationError] = useState<string | null>(null);

  const [statusFilter, setStatusFilter] = useState<AnalysisStatusValue | "">("");
  const [typeFilter, setTypeFilter] = useState<AnalysisSourceType | "">("");
  const [pageIndex, setPageIndex] = useState(0);

  const modelInfoQuery = useQuery({
    queryKey: ["system", "model"],
    queryFn: getModelInfo,
    staleTime: 60_000,
    retry: false,
  });
  const fusionMembers = modelInfoQuery.data?.fusion_members ?? [];

  const historyQuery = useQuery({
    queryKey: ["analyses", "list", statusFilter, typeFilter, pageIndex],
    queryFn: () =>
      listAnalyses({
        status: statusFilter,
        sourceType: typeFilter,
        limit: PAGE_SIZE,
        offset: pageIndex * PAGE_SIZE,
      }),
    retry: false,
  });

  const uploadMutation = useMutation({
    mutationFn: createAnalysis,
    onSuccess: (created) => {
      setSelectedFile(null);
      setUploadValidationError(null);
      void queryClient.invalidateQueries({ queryKey: ["analyses"] });
      navigate(`/live-analysis/${created.session_id}`);
    },
  });

  const handleSourceTypeChange = (nextType: "IMAGE" | "VIDEO") => {
    setSourceType(nextType);
    setSelectedFile(null);
    setUploadValidationError(null);
  };

  const handleFileChange = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0] ?? null;
    setUploadValidationError(null);
    uploadMutation.reset();
    if (!file) {
      setSelectedFile(null);
      return;
    }

    const lowerName = file.name.toLowerCase();
    const allowedExts = sourceType === "IMAGE" ? ALLOWED_IMAGE_EXTS : ALLOWED_VIDEO_EXTS;
    const maxMb = sourceType === "IMAGE" ? IMAGE_LIMIT_MB : VIDEO_LIMIT_MB;

    if (!allowedExts.some((ext) => lowerName.endsWith(ext))) {
      setSelectedFile(null);
      setUploadValidationError(
        `Seçilen dosya türü desteklenmiyor. İzin verilen uzantılar: ${allowedExts.join(", ")}`,
      );
      return;
    }

    if (file.size > maxMb * 1024 * 1024) {
      setSelectedFile(null);
      setUploadValidationError(`Dosya boyutu ${maxMb} MB sınırını aşıyor.`);
      return;
    }

    setSelectedFile(file);
  };

  const handleSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    setUploadValidationError(null);

    if (!selectedFile) {
      setUploadValidationError("Analiz başlatmak için önce bir görsel veya video dosyası seçin.");
      return;
    }

    const parsedConf = Number(confidence);
    if (!Number.isFinite(parsedConf) || parsedConf <= 0 || parsedConf > 1) {
      setUploadValidationError("Güven eşiği 0 ile 1 arasında geçerli bir değer olmalıdır.");
      return;
    }

    const hasLat = latitude.trim() !== "";
    const hasLon = longitude.trim() !== "";
    if (hasLat !== hasLon) {
      setUploadValidationError("Konum için enlem ve boylam birlikte girilmelidir.");
      return;
    }
    const lat = hasLat ? Number(latitude) : undefined;
    const lon = hasLon ? Number(longitude) : undefined;
    if (
      lat !== undefined &&
      (!Number.isFinite(lat) || lat < -90 || lat > 90 || !Number.isFinite(lon) || lon! < -180 || lon! > 180)
    ) {
      setUploadValidationError("Enlem [-90, 90], boylam [-180, 180] aralığında olmalıdır.");
      return;
    }

    uploadMutation.mutate({
      file: selectedFile,
      sourceType: isDemo ? "DEMO" : sourceType,
      confidenceThreshold: parsedConf,
      latitude: lat,
      longitude: lon,
      gpsTrack: sourceType === "VIDEO" ? gpsTrack : null,
      videoStartedAt: videoStartedAt || undefined,
      realtimeReplay: sourceType === "VIDEO" && realtimeReplay,
    });
  };

  const allowedAccept =
    sourceType === "IMAGE" ? ".jpg,.jpeg,.png,.webp,image/*" : ".mp4,.avi,.mov,.mkv,video/*";

  return (
    <div className="space-y-6">
      <CameraStartCard />
      <Card>
        <CardHeader>
          <div>
            <CardTitle>Yeni Yol Hasarı Analizi Başlat</CardTitle>
            <CardDescription>
              Görsel veya video yükleyerek arka plan YOLO/ByteTrack analiz sırasına iş ekleyin
            </CardDescription>
          </div>
        </CardHeader>

        <form onSubmit={handleSubmit} className="space-y-5">
          <div className="grid gap-4 md:grid-cols-2">
            <div>
              <span className="mb-2 block text-xs font-medium text-[var(--rg-text-primary)]">
                Kaynak Türü
              </span>
              <div className="grid grid-cols-2 gap-2">
                <button
                  type="button"
                  onClick={() => handleSourceTypeChange("IMAGE")}
                  className={[
                    "flex items-center justify-center gap-2 rounded-lg border px-3 py-2.5 text-sm font-medium transition-colors",
                    sourceType === "IMAGE"
                      ? "border-[var(--rg-blue)] bg-blue-50 text-[var(--rg-blue)]"
                      : "border-[var(--rg-border)] bg-white text-[var(--rg-text-secondary)] hover:bg-slate-50",
                  ].join(" ")}
                >
                  <FileImage className="h-4 w-4" aria-hidden="true" />
                  Görsel (IMAGE)
                </button>
                <button
                  type="button"
                  onClick={() => handleSourceTypeChange("VIDEO")}
                  className={[
                    "flex items-center justify-center gap-2 rounded-lg border px-3 py-2.5 text-sm font-medium transition-colors",
                    sourceType === "VIDEO"
                      ? "border-[var(--rg-blue)] bg-blue-50 text-[var(--rg-blue)]"
                      : "border-[var(--rg-border)] bg-white text-[var(--rg-text-secondary)] hover:bg-slate-50",
                  ].join(" ")}
                >
                  <FileVideo className="h-4 w-4" aria-hidden="true" />
                  Video (VIDEO)
                </button>
              </div>
              <p className="mt-1.5 text-xs text-[var(--rg-text-secondary)]">
                {sourceType === "IMAGE"
                  ? `Desteklenen formatlar: ${ALLOWED_IMAGE_EXTS.join(", ")} • Maks. ${IMAGE_LIMIT_MB} MB`
                  : `Desteklenen formatlar: ${ALLOWED_VIDEO_EXTS.join(", ")} • Maks. ${VIDEO_LIMIT_MB} MB`}
              </p>
              <label className="mt-2 flex items-start gap-2 text-xs text-[var(--rg-text-primary)]">
                <input
                  type="checkbox"
                  checked={isDemo}
                  onChange={(e) => setIsDemo(e.target.checked)}
                  className="mt-0.5"
                />
                <span>
                  <strong>DEMO olarak işaretle</strong> — örnek/sunum dosyası. Analiz ve tespitler her
                  yerde "DEMO" etiketiyle gösterilir.
                </span>
              </label>
            </div>

            <div>
              <label
                htmlFor="confidence-input"
                className="mb-2 block text-xs font-medium text-[var(--rg-text-primary)]"
              >
                Güven Eşiği (0.05 – 1.00)
              </label>
              <input
                id="confidence-input"
                type="number"
                step="0.05"
                min="0.05"
                max="1.0"
                value={confidence}
                onChange={(e) => setConfidence(e.target.value)}
                className="h-10 w-full rounded-lg border border-[var(--rg-border)] bg-white px-3 text-sm text-[var(--rg-text-primary)] outline-none focus:border-[var(--rg-blue)]"
              />
              <p className="mt-1.5 text-xs text-[var(--rg-text-secondary)]">
                {fusionMembers.length > 0
                  ? `Model birleştirme etkin: kalibre eşikler kullanılır (${fusionMembers
                      .map((m) => `${m.name} ≥ ${m.min_confidence ?? "bu değer"}`)
                      .join(", ")}).`
                  : "Varsayılan eşik 0.35. Düşük eşik daha fazla aday tespit döndürür."}
              </p>
            </div>

            <fieldset className="md:col-span-2">
              <legend className="mb-2 block text-xs font-medium text-[var(--rg-text-primary)]">
                Çekim konumu (isteğe bağlı)
              </legend>
              <div className="grid gap-3 sm:grid-cols-2">
                <div>
                  <label htmlFor="lat-input" className="sr-only">Enlem</label>
                  <input
                    id="lat-input"
                    type="number"
                    step="any"
                    inputMode="decimal"
                    placeholder="Enlem (ör. 39.92077)"
                    value={latitude}
                    onChange={(e) => setLatitude(e.target.value)}
                    className="h-10 w-full rounded-lg border border-[var(--rg-border)] bg-white px-3 text-sm outline-none focus:border-[var(--rg-blue)]"
                  />
                </div>
                <div>
                  <label htmlFor="lon-input" className="sr-only">Boylam</label>
                  <input
                    id="lon-input"
                    type="number"
                    step="any"
                    inputMode="decimal"
                    placeholder="Boylam (ör. 32.85411)"
                    value={longitude}
                    onChange={(e) => setLongitude(e.target.value)}
                    className="h-10 w-full rounded-lg border border-[var(--rg-border)] bg-white px-3 text-sm outline-none focus:border-[var(--rg-blue)]"
                  />
                </div>
              </div>
              <p className="mt-1.5 text-xs text-[var(--rg-text-secondary)]">
                Boş bırakılırsa görsellerde EXIF GPS okunur; bulunamazsa kayıt konumsuz saklanır.
                Videoda girilen konum tüm tespitlere yaklaşık konum olarak uygulanır.
              </p>
              {sourceType === "VIDEO" && (
                <div className="mt-3 grid gap-3 sm:grid-cols-2">
                  <div>
                    <label htmlFor="gpx-input" className="mb-1 block text-xs font-medium text-[var(--rg-text-primary)]">
                      GPS izi (.gpx, isteğe bağlı)
                    </label>
                    <input
                      id="gpx-input"
                      type="file"
                      accept=".gpx,application/gpx+xml"
                      onChange={(e) => setGpsTrack(e.target.files?.[0] ?? null)}
                      className="block w-full text-xs"
                    />
                  </div>
                  <div>
                    <label htmlFor="video-start-input" className="mb-1 block text-xs font-medium text-[var(--rg-text-primary)]">
                      Video başlangıç zamanı (isteğe bağlı)
                    </label>
                    <input
                      id="video-start-input"
                      type="datetime-local"
                      step="1"
                      value={videoStartedAt}
                      disabled={!gpsTrack}
                      onChange={(e) => setVideoStartedAt(e.target.value)}
                      className="h-9 w-full rounded-lg border border-[var(--rg-border)] bg-white px-2 text-xs disabled:opacity-50"
                    />
                  </div>
                  <p className="text-xs text-[var(--rg-text-secondary)] sm:col-span-2">
                    GPX verilirse her tespitin konumu video zamanına göre izden hesaplanır (elle girilen
                    koordinatın yerine geçer). Başlangıç zamanı boşsa iz videoyla aynı anda başlamış kabul
                    edilir. İzin kapsamadığı anlara konum atanmaz.
                  </p>
                  <label className="flex items-start gap-2 text-xs text-[var(--rg-text-primary)] sm:col-span-2">
                    <input
                      type="checkbox"
                      checked={realtimeReplay}
                      onChange={(e) => setRealtimeReplay(e.target.checked)}
                      className="mt-0.5"
                    />
                    <span>
                      <span className="font-medium">Gerçek zamanlı oynat (kayıt tekrarı)</span>
                      <span className="block text-[var(--rg-text-secondary)]">
                        Video çekildiği hızda, canlı kamera gibi işlenir: işlenmiş görüntü canlı izlenir,
                        tespitler oynatma sırasında haritaya düşer. Oturum &quot;Kayıt tekrarı&quot; olarak
                        etiketlenir.
                      </span>
                    </span>
                  </label>
                </div>
              )}
            </fieldset>
          </div>

          <div>
            <label
              htmlFor="analysis-file-input"
              className="mb-2 block text-xs font-medium text-[var(--rg-text-primary)]"
            >
              Medya Dosyası Seçimi
            </label>
            <div className="flex flex-col gap-3 rounded-lg border border-dashed border-[var(--rg-border)] bg-[var(--rg-bg)] p-4 sm:flex-row sm:items-center sm:justify-between">
              <div className="flex items-center gap-3">
                <UploadCloud className="h-6 w-6 shrink-0 text-[var(--rg-blue)]" aria-hidden="true" />
                <div>
                  <input
                    id="analysis-file-input"
                    type="file"
                    accept={allowedAccept}
                    onChange={handleFileChange}
                    className="block w-full text-xs text-[var(--rg-text-secondary)] file:mr-3 file:rounded-md file:border file:border-[var(--rg-border)] file:bg-white file:px-3 file:py-1.5 file:text-xs file:font-medium file:text-[var(--rg-text-primary)] hover:file:bg-slate-50"
                  />
                  {selectedFile && (
                    <p className="mt-1 text-xs font-medium text-[var(--rg-text-primary)]">
                      Seçili: {selectedFile.name} (
                      {(selectedFile.size / (1024 * 1024)).toFixed(2)} MB)
                    </p>
                  )}
                </div>
              </div>

              <Button
                type="submit"
                loading={uploadMutation.isPending}
                disabled={uploadMutation.isPending}
                icon={<UploadCloud className="h-4 w-4" aria-hidden="true" />}
              >
                {uploadMutation.isPending ? "Dosya Yükleniyor..." : "Yükle ve Analizi Başlat"}
              </Button>
            </div>
          </div>

          {uploadMutation.isPending && (
            <div
              role="status"
              className="rounded-lg border border-blue-200 bg-blue-50 px-3.5 py-2.5 text-xs font-medium text-[#2563EB]"
            >
              Dosya sunucuya yükleniyor ve format/bütünlük doğrulaması yapılıyor. Tamamlandığında analiz
              otomatik olarak kuyruğa alınacaktır.
            </div>
          )}

          {(uploadValidationError || uploadMutation.isError) && (
            <div
              role="alert"
              className="rounded-lg border border-red-200 bg-red-50 px-3.5 py-2.5 text-xs font-medium text-[#DC2626]"
            >
              {uploadValidationError ?? uploadMutation.error?.message}
            </div>
          )}
        </form>
      </Card>

      <Card>
        <CardHeader>
          <div>
            <CardTitle>Analiz Geçmişi</CardTitle>
            <CardDescription>
              Başlatılan analiz oturumlarının canlı durumu, tespit sayıları ve detay bağlantıları
            </CardDescription>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <select
              aria-label="Durum filtresi"
              value={statusFilter}
              onChange={(e) => {
                setStatusFilter(e.target.value as AnalysisStatusValue | "");
                setPageIndex(0);
              }}
              className="h-8 rounded-lg border border-[var(--rg-border)] bg-white px-2.5 text-xs text-[var(--rg-text-primary)]"
            >
              <option value="">Tüm Durumlar</option>
              <option value="QUEUED">Kuyrukta</option>
              <option value="PROCESSING">İşleniyor</option>
              <option value="COMPLETED">Tamamlandı</option>
              <option value="FAILED">Başarısız</option>
              <option value="CANCELLED">İptal Edildi</option>
            </select>

            <select
              aria-label="Kaynak türü filtresi"
              value={typeFilter}
              onChange={(e) => {
                setTypeFilter(e.target.value as AnalysisSourceType | "");
                setPageIndex(0);
              }}
              className="h-8 rounded-lg border border-[var(--rg-border)] bg-white px-2.5 text-xs text-[var(--rg-text-primary)]"
            >
              <option value="">Tüm Kaynaklar</option>
              <option value="IMAGE">Görsel</option>
              <option value="VIDEO">Video</option>
              <option value="DEMO">Demo</option>
            </select>

            <Button
              variant="secondary"
              size="sm"
              loading={historyQuery.isFetching}
              icon={<RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />}
              onClick={() => void historyQuery.refetch()}
            >
              Yenile
            </Button>
          </div>
        </CardHeader>

        {historyQuery.isLoading && <LoadingState message="Analiz geçmişi yükleniyor..." />}

        {historyQuery.isError && (
          <ErrorState
            title="Analiz Geçmişi Alınamadı"
            message={historyQuery.error.message}
            onRetry={() => void historyQuery.refetch()}
          />
        )}

        {historyQuery.data && historyQuery.data.items.length === 0 && (
          <EmptyState
            title="Henüz analiz kaydı bulunmuyor"
            description="Yukarıdaki formdan ilk görsel veya video analizini başlatabilirsiniz."
          />
        )}

        {historyQuery.data && historyQuery.data.items.length > 0 && (
          <>
            <div className="relative overflow-x-auto">
              <table className="w-full min-w-[680px] text-left text-sm">
                <thead>
                  <tr className="border-b border-[var(--rg-border)] text-xs font-semibold text-[var(--rg-text-secondary)]">
                    <th className="py-2.5 pr-3">ID</th>
                    <th className="py-2.5 pr-3">Kaynak</th>
                    <th className="py-2.5 pr-3">Tür</th>
                    <th className="py-2.5 pr-3">Durum</th>
                    <th className="py-2.5 pr-3">Kare</th>
                    <th className="py-2.5 pr-3">Tespit</th>
                    <th className="py-2.5 pr-3">Oluşturulma</th>
                    <th className="py-2.5 text-right">İşlem</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--rg-border)]">
                  {historyQuery.data.items.map((item) => (
                    <tr key={item.id} className="hover:bg-slate-50/70">
                      <td className="py-3 pr-3 font-medium text-[var(--rg-text-primary)]">
                        #{item.id}
                      </td>
                      <td className="max-w-[220px] truncate py-3 pr-3 text-[var(--rg-text-primary)]">
                        {item.source_name}
                      </td>
                      <td className="py-3 pr-3 text-xs font-medium text-[var(--rg-text-secondary)]">
                        {item.source_type}
                      </td>
                      <td className="py-3 pr-3">
                        <AnalysisStatusBadge status={item.status} />
                      </td>
                      <td className="py-3 pr-3 text-xs text-[var(--rg-text-secondary)]">
                        {item.total_frames != null
                          ? `${item.frames_processed} / ${item.total_frames}`
                          : item.frames_processed}
                      </td>
                      <td className="py-3 pr-3 font-semibold text-[var(--rg-text-primary)]">
                        {item.detection_count}
                      </td>
                      <td className="py-3 pr-3 text-xs text-[var(--rg-text-secondary)]">
                        {formatTimestamp(item.created_at)}
                      </td>
                      <td className="py-3 text-right">
                        <Link
                          to={`/live-analysis/${item.id}`}
                          className="inline-flex items-center gap-1 text-xs font-medium text-[var(--rg-blue)] hover:underline"
                        >
                          <span>Detay</span>
                          <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
                        </Link>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="mt-4 flex items-center justify-between border-t border-[var(--rg-border)] pt-3 text-xs text-[var(--rg-text-secondary)]">
              <span>
                Toplam {historyQuery.data.total} analiz • Sayfa {pageIndex + 1}
              </span>
              <div className="flex gap-2">
                <Button
                  variant="secondary"
                  size="sm"
                  disabled={pageIndex === 0}
                  onClick={() => setPageIndex((p) => Math.max(0, p - 1))}
                >
                  Önceki
                </Button>
                <Button
                  variant="secondary"
                  size="sm"
                  disabled={(pageIndex + 1) * PAGE_SIZE >= historyQuery.data.total}
                  onClick={() => setPageIndex((p) => p + 1)}
                >
                  Sonraki
                </Button>
              </div>
            </div>
          </>
        )}
      </Card>
    </div>
  );
}

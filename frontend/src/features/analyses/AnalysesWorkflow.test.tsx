import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { AnalysesPage } from "./AnalysesPage";
import { AnalysisDetailPage } from "./AnalysisDetailPage";

function renderAnalysesRoute(initialPath: string) {
  const queryClient = new QueryClient({
    defaultOptions: {
      queries: { retry: false },
      mutations: { retry: false },
    },
  });

  return render(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter initialEntries={[initialPath]}>
        <Routes>
          <Route path="/live-analysis" element={<AnalysesPage />} />
          <Route path="/live-analysis/:sessionId" element={<AnalysisDetailPage />} />
          <Route path="/detections/:detectionId" element={<div>Tespit Detay Sayfası</div>} />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

describe("AnalysesWorkflow", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    document.cookie = "roadguard_csrf=test-csrf-token; path=/";
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it("validates invalid file type, uploads valid FormData, and shows history", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.includes("/analyses?") || url.endsWith("/analyses")) {
        if ((init?.method ?? "GET").toUpperCase() === "POST") {
          expect(init?.body).toBeInstanceOf(FormData);
          return new Response(
            JSON.stringify({
              session_id: 77,
              source_type: "IMAGE",
              source_name: "road.png",
              status: "QUEUED",
              confidence_threshold: 0.35,
              total_frames: 1,
              created_at: "2026-12-01T12:00:00Z",
            }),
            { status: 202, headers: { "Content-Type": "application/json" } },
          );
        }
        return new Response(
          JSON.stringify({
            items: [
              {
                id: 12,
                source_type: "VIDEO",
                source_name: "cadde.mp4",
                status: "COMPLETED",
                confidence_threshold: 0.35,
                frames_processed: 30,
                total_frames: 30,
                progress_percent: 100,
                avg_fps: 24.5,
                avg_latency_ms: 32.0,
                detection_count: 2,
                cancellable: false,
                cancel_requested: false,
                error_message: null,
                created_at: "2026-12-01T11:50:00Z",
                started_at: "2026-12-01T11:50:05Z",
                ended_at: "2026-12-01T11:50:15Z",
              },
            ],
            total: 1,
            limit: 10,
            offset: 0,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }

      if (url.includes("/analyses/77")) {
        return new Response(
          JSON.stringify({
            id: 77,
            source_type: "IMAGE",
            source_name: "road.png",
            status: "QUEUED",
            confidence_threshold: 0.35,
            frames_processed: 0,
            total_frames: 1,
            progress_percent: 0,
            avg_fps: null,
            avg_latency_ms: null,
            detection_count: 0,
            cancellable: true,
            cancel_requested: false,
            error_message: null,
            created_at: "2026-12-01T12:00:00Z",
            started_at: null,
            ended_at: null,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }

      return new Response("{}", { status: 404 });
    });
    vi.stubGlobal("fetch", fetchMock);

    renderAnalysesRoute("/live-analysis");

    expect(await screen.findByText("cadde.mp4")).toBeInTheDocument();
    expect(screen.getByText("#12")).toBeInTheDocument();

    const fileInput = screen.getByLabelText("Medya Dosyası Seçimi");
    const badFile = new File(["bad"], "malware.exe", { type: "application/octet-stream" });
    fireEvent.change(fileInput, { target: { files: [badFile] } });
    expect(screen.getByRole("alert")).toHaveTextContent("desteklenmiyor");

    const goodFile = new File(["pngbytes"], "road.png", { type: "image/png" });
    fireEvent.change(fileInput, { target: { files: [goodFile] } });
    fireEvent.click(screen.getByRole("button", { name: /Yükle ve Analizi Başlat/i }));

    expect(await screen.findByText(/Analiz #77/i)).toBeInTheDocument();
    expect(screen.getByText("Kuyrukta")).toBeInTheDocument();
  });

  it("sends the real-time replay flag only for videos and labels replay sessions", async () => {
    let sent: FormData | null = null;
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("/analyses") && (init?.method ?? "GET").toUpperCase() === "POST") {
        sent = init?.body as FormData;
        return new Response(
          JSON.stringify({
            session_id: 88,
            source_type: "VIDEO",
            source_name: "yuruyus.mp4",
            status: "QUEUED",
            confidence_threshold: 0.35,
            total_frames: null,
            created_at: "2026-12-23T10:00:00Z",
          }),
          { status: 202, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.includes("/analyses/88")) {
        return new Response(
          JSON.stringify({
            id: 88,
            source_type: "VIDEO",
            source_name: "yuruyus.mp4",
            status: "COMPLETED",
            confidence_threshold: 0.35,
            frames_processed: 90,
            total_frames: 90,
            progress_percent: 100,
            avg_fps: 29.0,
            avg_latency_ms: 30.0,
            detection_count: 0,
            cancellable: false,
            cancel_requested: false,
            realtime_replay: true,
            error_message: null,
            created_at: "2026-12-23T10:00:00Z",
            started_at: "2026-12-23T10:00:01Z",
            ended_at: "2026-12-23T10:00:04Z",
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.includes("/analyses")) {
        return new Response(JSON.stringify({ items: [], total: 0, limit: 10, offset: 0 }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response("{}", { status: 404 });
    });
    vi.stubGlobal("fetch", fetchMock);

    renderAnalysesRoute("/live-analysis");

    expect(screen.queryByText(/Gerçek zamanlı oynat/i)).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Video \(VIDEO\)/i }));
    fireEvent.click(screen.getByRole("checkbox", { name: /Gerçek zamanlı oynat/i }));
    const video = new File(["mp4bytes"], "yuruyus.mp4", { type: "video/mp4" });
    fireEvent.change(screen.getByLabelText("Medya Dosyası Seçimi"), { target: { files: [video] } });
    fireEvent.click(screen.getByRole("button", { name: /Yükle ve Analizi Başlat/i }));

    expect(await screen.findByText(/Analiz #88/i)).toBeInTheDocument();
    expect(sent).not.toBeNull();
    expect(sent!.get("realtime_replay")).toBe("true");
    expect(sent!.get("source_type")).toBe("VIDEO");
    expect(screen.getByText("KAYIT TEKRARI")).toBeInTheDocument();
  });

  it("displays upload errors from backend API cleanly", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("/analyses") && (init?.method ?? "GET").toUpperCase() === "POST") {
        return new Response(
          JSON.stringify({
            error: {
              code: "INVALID_FILE_SIGNATURE",
              message: "Dosya içeriği bildirilen medya formatıyla eşleşmiyor.",
              details: null,
            },
          }),
          { status: 415, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response(
        JSON.stringify({ items: [], total: 0, limit: 10, offset: 0 }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    });
    vi.stubGlobal("fetch", fetchMock);

    renderAnalysesRoute("/live-analysis");

    const fileInput = screen.getByLabelText("Medya Dosyası Seçimi");
    const goodExtBadBytes = new File(["not-a-png"], "fake.png", { type: "image/png" });
    fireEvent.change(fileInput, { target: { files: [goodExtBadBytes] } });
    fireEvent.click(screen.getByRole("button", { name: /Yükle ve Analizi Başlat/i }));

    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Dosya içeriği bildirilen medya formatıyla eşleşmiyor.",
    );
  });

  it("polls processing session, stops polling on COMPLETED, and renders results/evidence", async () => {
    let pollCount = 0;
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("/analyses/99/results")) {
        return new Response(
          JSON.stringify({
            session: {
              id: 99,
              source_type: "IMAGE",
              source_name: "pothole.jpg",
              status: "COMPLETED",
              confidence_threshold: 0.35,
              frames_processed: 1,
              total_frames: 1,
              progress_percent: 100,
              avg_fps: 12.5,
              avg_latency_ms: 80.0,
              detection_count: 1,
              cancellable: false,
              cancel_requested: false,
              error_message: null,
              created_at: "2026-12-01T12:00:00Z",
              started_at: "2026-12-01T12:00:01Z",
              ended_at: "2026-12-01T12:00:02Z",
            },
            items: [
              {
                id: 501,
                event_key: "s99-f0-d0",
                session_id: 99,
                track_id: null,
                damage_type: "POTHOLE",
                raw_class_name: "pothole",
                confidence: 0.89,
                priority_score: 82.4,
                priority_level: "CRITICAL",
                bbox: { x: 10, y: 20, width: 100, height: 80 },
                frame_width: 1280,
                frame_height: 720,
                video_position_ms: null,
                detected_at: "2026-12-01T12:00:02Z",
                source_type: "IMAGE",
                source_name: "pothole.jpg",
                status: "PENDING",
                evidence: {
                  id: 301,
                  original_url: "/api/v1/evidence/301/original",
                  annotated_url: "/api/v1/evidence/301/annotated",
                  thumbnail_url: "/api/v1/evidence/301/thumbnail",
                },
                latest_history: null,
              },
            ],
            total: 1,
            limit: 50,
            offset: 0,
            by_damage_type: { POTHOLE: 1 },
            by_priority_level: { CRITICAL: 1 },
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }

      if (url.endsWith("/analyses/99")) {
        pollCount += 1;
        const completed = pollCount >= 2;
        return new Response(
          JSON.stringify({
            id: 99,
            source_type: "IMAGE",
            source_name: "pothole.jpg",
            status: completed ? "COMPLETED" : "PROCESSING",
            confidence_threshold: 0.35,
            frames_processed: completed ? 1 : 0,
            total_frames: 1,
            progress_percent: completed ? 100 : 0,
            avg_fps: completed ? 12.5 : null,
            avg_latency_ms: completed ? 80.0 : null,
            detection_count: completed ? 1 : 0,
            cancellable: !completed,
            cancel_requested: false,
            error_message: null,
            created_at: "2026-12-01T12:00:00Z",
            started_at: "2026-12-01T12:00:01Z",
            ended_at: completed ? "2026-12-01T12:00:02Z" : null,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }

      return new Response("{}", { status: 404 });
    });
    vi.stubGlobal("fetch", fetchMock);

    renderAnalysesRoute("/live-analysis/99");

    expect(await screen.findByText("İşleniyor")).toBeInTheDocument();

    // Wait for refetchInterval (2s) to transition to COMPLETED and stop polling
    expect(await screen.findByText("Tamamlandı", {}, { timeout: 4500 })).toBeInTheDocument();
    expect(await screen.findByText("POTHOLE: 1")).toBeInTheDocument();

    const img = screen.getByRole("img", { name: /Tespit #501 annotated/i });
    expect(img).toHaveAttribute("src", expect.stringContaining("/api/v1/evidence/301/annotated"));

    const callsAtCompletion = pollCount;
    await new Promise((r) => setTimeout(r, 2300));
    expect(pollCount).toBe(callsAtCompletion);
  }, 10000);

  it("supports cancelling an active job and renders authorization errors cleanly", async () => {
    let cancelled = false;
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("/analyses/44/cancel") && init?.method === "POST") {
        cancelled = true;
        return new Response(
          JSON.stringify({
            id: 44,
            source_type: "VIDEO",
            source_name: "road.avi",
            status: "CANCELLED",
            confidence_threshold: 0.35,
            frames_processed: 0,
            total_frames: null,
            progress_percent: null,
            avg_fps: null,
            avg_latency_ms: null,
            detection_count: 0,
            cancellable: false,
            cancel_requested: true,
            error_message: null,
            created_at: "2026-12-01T12:00:00Z",
            started_at: null,
            ended_at: "2026-12-01T12:00:05Z",
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.endsWith("/analyses/44")) {
        return new Response(
          JSON.stringify({
            id: 44,
            source_type: "VIDEO",
            source_name: "road.avi",
            status: cancelled ? "CANCELLED" : "QUEUED",
            confidence_threshold: 0.35,
            frames_processed: 0,
            total_frames: null,
            progress_percent: null,
            avg_fps: null,
            avg_latency_ms: null,
            detection_count: 0,
            cancellable: !cancelled,
            cancel_requested: cancelled,
            error_message: null,
            created_at: "2026-12-01T12:00:00Z",
            started_at: null,
            ended_at: cancelled ? "2026-12-01T12:00:05Z" : null,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.endsWith("/analyses/403")) {
        return new Response(
          JSON.stringify({
            error: {
              code: "FORBIDDEN",
              message: "Bu analiz oturumuna erişim yetkiniz bulunmuyor.",
              details: null,
            },
          }),
          { status: 403, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response("{}", { status: 404 });
    });
    vi.stubGlobal("fetch", fetchMock);

    const { unmount } = renderAnalysesRoute("/live-analysis/44");
    expect(await screen.findByText(/İlerleme yüzdesi belirsiz/i)).toBeInTheDocument();

    // Active video sessions are stopped from the live panel.
    fireEvent.click(screen.getByRole("button", { name: /^Durdur$/ }));
    await waitFor(() => {
      expect(screen.getByText("İptal Edildi")).toBeInTheDocument();
    });
    unmount();

    renderAnalysesRoute("/live-analysis/403");
    expect(
      await screen.findByText("Bu analiz oturumuna erişim yetkiniz bulunmuyor."),
    ).toBeInTheDocument();
  });
});

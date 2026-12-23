import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import type { AnalysisSessionItem } from "../../types/analysis";
import { LiveVideoPanel } from "./LiveVideoPanel";

const SESSION: AnalysisSessionItem = {
  id: 91,
  source_type: "CAMERA",
  source_name: "camera:0",
  status: "PROCESSING",
  confidence_threshold: 0.35,
  frames_processed: 120,
  total_frames: null,
  progress_percent: null,
  avg_fps: null,
  avg_latency_ms: null,
  detection_count: 0,
  cancellable: true,
  cancel_requested: false,
  pause_requested: false,
  error_message: null,
  created_at: "2026-12-02T10:00:00Z",
  started_at: "2026-12-02T10:00:01Z",
  ended_at: null,
};

function json(body: unknown) {
  return new Response(JSON.stringify(body), { status: 200, headers: { "Content-Type": "application/json" } });
}

describe("LiveVideoPanel", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    document.cookie = "roadguard_csrf=test-csrf-token; path=/";
  });

  it("streams backend MJPEG, shows measured metrics and sends pause/stop", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("/analyses/91/live")) {
        return json({
          session: SESSION,
          streaming: true,
          frame_index: 120,
          fps: 17.4,
          inference_ms: 38.2,
          total_ms: 55,
          detections_in_frame: 1,
          events_total: 3,
          events_by_class: { pothole: 2, longitudinal_crack: 1 },
          recent_events: [
            {
              event_key: "k1",
              damage_type: "POTHOLE",
              raw_class_name: "pothole",
              confidence: 0.81,
              detected_at_utc: "2026-12-02T10:01:00Z",
            },
          ],
          paused: false,
          updated_at_utc: "2026-12-02T10:01:00Z",
        });
      }
      if (url.endsWith("/analyses/91/pause") && init?.method === "POST") {
        return json({ ...SESSION, pause_requested: true });
      }
      if (url.endsWith("/analyses/91/cancel") && init?.method === "POST") {
        return json({ ...SESSION, cancel_requested: true });
      }
      return json(SESSION);
    });
    vi.stubGlobal("fetch", fetchMock);

    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    render(
      <QueryClientProvider client={client}>
        <LiveVideoPanel session={SESSION} />
      </QueryClientProvider>,
    );

    const img = screen.getByAltText("Analiz #91 işlenmiş canlı görüntü");
    expect(img.getAttribute("src")).toMatch(/\/analyses\/91\/stream\.mjpg\?a=\d+$/);

    expect(await screen.findByText("17.4")).toBeInTheDocument();
    expect(screen.getByText("38 ms")).toBeInTheDocument();
    expect(screen.getByText("Toplam 3 yeni olay")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Duraklat" }));
    await waitFor(() =>
      expect(fetchMock.mock.calls.some((c) => String((c as unknown[])[0]).endsWith("/analyses/91/pause"))).toBe(true),
    );

    fireEvent.click(screen.getByRole("button", { name: "Durdur ve Kaydet" }));
    await waitFor(() =>
      expect(fetchMock.mock.calls.some((c) => String((c as unknown[])[0]).endsWith("/analyses/91/cancel"))).toBe(true),
    );
  });

  it("labels a real-time replay as a recording, never as live", async () => {
    const replay: AnalysisSessionItem = {
      ...SESSION,
      source_type: "VIDEO",
      source_name: "yuruyus.mp4",
      realtime_replay: true,
    };
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => json({ ...replay, session: replay, recent_events: [], events_by_class: {}, paused: false })),
    );

    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    render(
      <QueryClientProvider client={client}>
        <LiveVideoPanel session={replay} />
      </QueryClientProvider>,
    );

    fireEvent.load(screen.getByAltText("Analiz #91 işlenmiş canlı görüntü"));
    expect(await screen.findByText(/OYNATILIYOR/)).toBeInTheDocument();
    expect(screen.queryByText("CANLI")).not.toBeInTheDocument();
    expect(screen.getByText("Kayıttan Gerçek Zamanlı Oynatma")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Durdur ve Kaydet" })).toBeInTheDocument();
  });
});

import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { DetectionDetailPage } from "../analyses/DetectionDetailPage";
import { DetectionsPage } from "./DetectionsPage";

const DETECTION = {
  id: 42,
  event_key: "ev-42",
  session_id: 7,
  track_id: 3,
  damage_type: "POTHOLE",
  raw_class_name: "pothole",
  confidence: 0.87,
  priority_score: 88.4,
  priority_level: "CRITICAL",
  bbox: { x: 1, y: 2, width: 30, height: 20 },
  frame_width: 640,
  frame_height: 480,
  video_position_ms: 4200,
  detected_at: "2026-12-01T09:00:00Z",
  source_type: "VIDEO",
  source_name: "cadde.mp4",
  status: "PENDING",
  evidence: {
    id: 9,
    original_url: "/api/v1/evidence/9/original",
    annotated_url: "/api/v1/evidence/9/annotated",
    thumbnail_url: "/api/v1/evidence/9/thumbnail",
  },
  latest_history: null,
  latitude: null,
  longitude: null,
};

const DETAIL = {
  ...DETECTION,
  priority_breakdown: {
    components: {
      severity: { value: 0.9, raw_weight: 0.35, normalized_weight: 0.58, contribution: 52.5 },
    },
    missing_components: ["recurrence", "location"],
  },
  session: null,
  status_history: [
    {
      id: 1,
      entry_type: "STATUS_CHANGE",
      old_status: null,
      new_status: "PENDING",
      changed_by: null,
      description: null,
      changed_at: "2026-12-01T09:00:01Z",
    },
  ],
};

function json(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function renderAt(path: string) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={[path]}>
        <Routes>
          <Route path="/detections" element={<DetectionsPage />} />
          <Route path="/detections/:detectionId" element={<DetectionDetailPage />} />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

describe("Detection management", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    document.cookie = "roadguard_csrf=test-csrf-token; path=/";
  });

  it("lists detections, passes filters to the API and links CSV export with same filters", async () => {
    const fetchMock = vi.fn(async () =>
      json({ items: [DETECTION], total: 1, limit: 25, offset: 0 }),
    );
    vi.stubGlobal("fetch", fetchMock);

    renderAt("/detections?damage_type=POTHOLE");

    expect(await screen.findByText("#42 · Çukur")).toBeInTheDocument();
    const table = screen.getByRole("table");
    expect(within(table).getByText("Kritik")).toBeInTheDocument();
    expect(within(table).getByText("%87.0")).toBeInTheDocument();
    expect(within(table).getByText("GPS yok")).toBeInTheDocument();

    const firstUrl = String((fetchMock.mock.calls[0] as unknown[])[0]);
    expect(firstUrl).toContain("/detections?");
    expect(firstUrl).toContain("damage_type=POTHOLE");
    expect(firstUrl).toContain("sort_by=detected_at");

    const exportLink = screen.getByRole("link", { name: /CSV Dışa Aktar/ });
    expect(exportLink.getAttribute("href")).toContain("/detections/export?damage_type=POTHOLE");

    fireEvent.change(screen.getByLabelText("Durum"), { target: { value: "PLANNED" } });
    await waitFor(() => {
      const urls = fetchMock.mock.calls.map((c) => String((c as unknown[])[0]));
      expect(urls.some((u) => u.includes("status=PLANNED") && u.includes("damage_type=POTHOLE"))).toBe(true);
    });
  });

  it("shows an empty state when nothing matches", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => json({ items: [], total: 0, limit: 25, offset: 0 })));
    renderAt("/detections");
    expect(await screen.findByText("Kayıt bulunamadı")).toBeInTheDocument();
  });

  it("changes status after confirmation using PATCH with CSRF header", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("/detections/42/status")) {
        expect(init?.method).toBe("PATCH");
        expect((init?.headers as Record<string, string>)["X-CSRF-Token"]).toBe("test-csrf-token");
        expect(JSON.parse(String(init?.body))).toMatchObject({ status: "PLANNED" });
        return json({
          ...DETAIL,
          status: "PLANNED",
          status_history: [
            ...DETAIL.status_history,
            {
              id: 2,
              entry_type: "STATUS_CHANGE",
              old_status: "PENDING",
              new_status: "PLANNED",
              changed_by: 1,
              description: null,
              changed_at: "2026-12-01T10:00:00Z",
            },
          ],
        });
      }
      return json(DETAIL);
    });
    vi.stubGlobal("fetch", fetchMock);

    renderAt("/detections/42");

    expect(await screen.findByText("Tespit #42 — Çukur")).toBeInTheDocument();
    expect(screen.getByText(/Hasar şiddeti/)).toBeInTheDocument();
    expect(screen.getByText(/Tekrarlanma sıklığı, Konum önemi/)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Bakım Planla" }));
    const dialog = await screen.findByRole("dialog");
    fireEvent.click(within(dialog).getByRole("button", { name: "Güncelle" }));

    expect(await screen.findByText("İncelenecek → Bakım Planlandı")).toBeInTheDocument();
    expect(fetchMock.mock.calls.some((c) => String((c as unknown[])[0]).endsWith("/status"))).toBe(true);
  });
});

import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { RecordingsPanel } from "./RecordingsPanel";

function renderPanel() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <RecordingsPanel sessionId={18} live={false} />
    </QueryClientProvider>,
  );
}

describe("RecordingsPanel", () => {
  beforeEach(() => vi.restoreAllMocks());

  it("lists recorded parts as playable, downloadable videos", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        new Response(
          JSON.stringify({
            session_id: 18,
            parts: [
              { name: "session_18_part001.mp4", size_bytes: 52 * 1024 ** 2 },
              { name: "session_18_part002.mp4", size_bytes: 3 * 1024 ** 2 },
            ],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      ),
    );
    renderPanel();

    expect(await screen.findByText("Parça 1 · 52 MB")).toBeInTheDocument();
    expect(screen.getByText("Parça 2 · 3 MB")).toBeInTheDocument();
    const video = screen.getByLabelText("Sürüş videosu parça 1");
    expect(video.getAttribute("src")).toBe("/api/v1/analyses/18/recordings/session_18_part001.mp4");
    expect(screen.getAllByText("İndir")).toHaveLength(2);
  });

  it("says when nothing has been recorded yet", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        new Response(JSON.stringify({ session_id: 18, parts: [] }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      ),
    );
    renderPanel();
    expect(await screen.findByText("Henüz tamamlanmış video parçası yok.")).toBeInTheDocument();
  });
});

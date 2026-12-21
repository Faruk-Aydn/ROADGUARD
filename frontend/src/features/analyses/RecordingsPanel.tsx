import { useQuery } from "@tanstack/react-query";
import { Download, Film } from "lucide-react";

import { Card, CardDescription, CardHeader, CardTitle } from "../../components/ui/Card";
import { buildRecordingUrl, getRecordings } from "../../services/apiClient";

function formatSize(bytes: number): string {
  if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(1)} GB`;
  return `${Math.max(1, Math.round(bytes / 1024 ** 2))} MB`;
}

/** Annotated drive video of a live camera session, saved in 5-minute parts. */
export function RecordingsPanel({ sessionId, live }: { sessionId: number; live: boolean }) {
  const query = useQuery({
    queryKey: ["recordings", sessionId],
    queryFn: () => getRecordings(sessionId),
    // A new part is completed every 5 minutes while the session runs.
    refetchInterval: live ? 30_000 : false,
  });
  const parts = query.data?.parts ?? [];

  return (
    <Card>
      <CardHeader>
        <div>
          <CardTitle>
            <span className="inline-flex items-center gap-2">
              <Film className="h-4 w-4" aria-hidden="true" />
              Sürüş Videosu
            </span>
          </CardTitle>
          <CardDescription>
            Canlı görüntü, tespit kutularıyla birlikte 5 dakikalık parçalar halinde kaydedilir.
            {live && " Kayıt sürüyor; her parça tamamlandığında burada görünür."}
          </CardDescription>
        </div>
      </CardHeader>
      {query.isError ? (
        <p className="text-sm text-red-600">Video listesi alınamadı.</p>
      ) : parts.length === 0 ? (
        <p className="text-sm text-[var(--rg-text-secondary)]">
          {query.isLoading ? "Yükleniyor…" : "Henüz tamamlanmış video parçası yok."}
        </p>
      ) : (
        <div className="space-y-4">
          {parts.map((part, index) => {
            const url = buildRecordingUrl(sessionId, part.name);
            return (
              <div key={part.name} className="space-y-2">
                <div className="flex items-center justify-between text-sm">
                  <span className="font-medium">
                    Parça {index + 1} · {formatSize(part.size_bytes)}
                  </span>
                  <a
                    href={url}
                    download={part.name}
                    className="inline-flex items-center gap-1 text-xs font-medium text-[var(--rg-blue)] hover:underline"
                  >
                    <Download className="h-3.5 w-3.5" aria-hidden="true" />
                    İndir
                  </a>
                </div>
                <video
                  src={url}
                  controls
                  preload="metadata"
                  className="w-full rounded-lg bg-black"
                  aria-label={`Sürüş videosu parça ${index + 1}`}
                />
              </div>
            );
          })}
        </div>
      )}
    </Card>
  );
}

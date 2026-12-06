import { useQuery } from "@tanstack/react-query";
import { MapPin } from "lucide-react";
import { Link } from "react-router-dom";

import { PriorityBadge, StatusBadge } from "../../components/ui/Badge";
import { Card, CardDescription, CardHeader, CardTitle } from "../../components/ui/Card";
import { RAW_CLASS_LABELS, formatDateTime } from "../../lib/format";
import { getNearbyDetections } from "../../services/apiClient";
import type { DetectionDetailResponse } from "../../types/analysis";

/** Other detections at the same damage point (recurrence radius), newest first. */
export function NearbyDetections({ det }: { det: DetectionDetailResponse }) {
  const hasGps = det.latitude != null && det.longitude != null;
  const query = useQuery({
    queryKey: ["detections", "nearby", det.id],
    queryFn: () => getNearbyDetections(det.id),
    enabled: hasGps,
  });
  const radius = query.data?.radius_m ?? 15;
  const items = query.data?.items ?? [];
  const first = items.length ? items[items.length - 1] : null;

  return (
    <Card>
      <CardHeader>
        <div>
          <CardTitle>Aynı Noktadaki Tespit Geçmişi</CardTitle>
          <CardDescription>
            {radius} m içindeki diğer tespitler; öncelikteki “tekrar” bileşeni bu kayıtlardan hesaplanır
          </CardDescription>
        </div>
        <MapPin className="h-4 w-4 text-[var(--rg-text-secondary)]" aria-hidden="true" />
      </CardHeader>

      {!hasGps ? (
        <p className="text-sm text-[var(--rg-text-secondary)]">
          Bu tespitin konum bilgisi olmadığı için aynı noktadaki kayıtlar aranamaz.
        </p>
      ) : query.isLoading ? (
        <p className="text-sm text-[var(--rg-text-secondary)]">Yükleniyor…</p>
      ) : query.isError ? (
        <p role="alert" className="text-sm text-[#DC2626]">{query.error.message}</p>
      ) : items.length === 0 ? (
        <p className="text-sm text-[var(--rg-text-secondary)]">
          Bu noktada başka tespit yok; hasar ilk kez kaydedildi.
        </p>
      ) : (
        <>
          <p className="mb-3 text-sm text-[var(--rg-text-primary)]">
            Bu noktada toplam <strong>{items.length + 1}</strong> tespit
            {first && <> · ilk kayıt {formatDateTime(first.detected_at)}</>}
          </p>
          <div className="relative overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="text-xs text-[var(--rg-text-secondary)]">
                <tr>
                  <th scope="col" className="pb-2 font-semibold">Tespit</th>
                  <th scope="col" className="pb-2 font-semibold">Zaman</th>
                  <th scope="col" className="pb-2 font-semibold">Sınıf</th>
                  <th scope="col" className="pb-2 font-semibold">Öncelik</th>
                  <th scope="col" className="pb-2 font-semibold">Durum</th>
                  <th scope="col" className="pb-2 text-right font-semibold">Mesafe</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--rg-border)]">
                {items.map((n) => (
                  <tr key={n.id}>
                    <td className="py-2">
                      <Link to={`/detections/${n.id}`} className="font-medium text-[var(--rg-blue)] hover:underline">
                        #{n.id}
                      </Link>
                    </td>
                    <td className="py-2 text-xs whitespace-nowrap">{formatDateTime(n.detected_at)}</td>
                    <td className="py-2 text-xs">{RAW_CLASS_LABELS[n.raw_class_name] ?? n.raw_class_name}</td>
                    <td className="py-2"><PriorityBadge priority={n.priority_level} /></td>
                    <td className="py-2"><StatusBadge status={n.status} /></td>
                    <td className="py-2 text-right text-xs whitespace-nowrap">{n.distance_m.toFixed(1)} m</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </Card>
  );
}

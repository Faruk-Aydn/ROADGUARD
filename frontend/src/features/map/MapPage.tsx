import "leaflet/dist/leaflet.css";

import { useQuery } from "@tanstack/react-query";
import { latLngBounds } from "leaflet";
import { MapPinOff } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { CircleMarker, MapContainer, Popup, TileLayer, useMap } from "react-leaflet";
import { Link } from "react-router-dom";

import { FilterBar } from "../../components/data/FilterBar";
import { ErrorState } from "../../components/feedback/ErrorState";
import { LoadingState } from "../../components/feedback/LoadingState";
import { PriorityBadge, StatusBadge } from "../../components/ui/Badge";
import { Card, CardDescription, CardHeader, CardTitle } from "../../components/ui/Card";
import { useDetectionFilters } from "../../hooks/useDetectionFilters";
import {
  DAMAGE_TYPE_LABELS,
  PRIORITY_COLORS,
  PRIORITY_LABELS,
  formatDateTime,
  formatPercent,
} from "../../lib/format";
import { getMapIncidents, resolveApiBaseUrl } from "../../services/apiClient";
import type { MapIncident } from "../../types/detections";

const TURKEY_CENTER: [number, number] = [39.0, 35.0];

function apiAssetUrl(path: string): string {
  return path.startsWith("/api/v1") ? `${resolveApiBaseUrl()}${path.slice("/api/v1".length)}` : path;
}

function FitToMarkers({ items }: { items: MapIncident[] }) {
  const map = useMap();
  useEffect(() => {
    if (items.length === 0) return;
    const bounds = latLngBounds(items.map((i) => [i.latitude, i.longitude] as [number, number]));
    map.fitBounds(bounds, { padding: [40, 40], maxZoom: 16 });
  }, [items, map]);
  return null;
}

export function MapPage() {
  const { filters, setFilters, apiFilters } = useDetectionFilters();
  const [selectedId, setSelectedId] = useState<number | null>(null);

  const mapFilters = useMemo(() => ({ ...apiFilters, has_gps: undefined }), [apiFilters]);
  const incidentsQuery = useQuery({
    queryKey: ["map", "incidents", mapFilters],
    queryFn: () => getMapIncidents(mapFilters),
    retry: false,
    // New in-vehicle detections appear while driving (worker checkpoints every ~15 s).
    refetchInterval: 15_000,
  });

  const items = incidentsQuery.data?.items ?? [];
  const selected = items.find((i) => i.id === selectedId) ?? null;
  const noGpsLink = `/detections?${new URLSearchParams({
    ...Object.fromEntries(Object.entries(filters).filter(([, v]) => v)),
    has_gps: "false",
  }).toString()}`;

  return (
    <div className="space-y-6">
      <Card>
        <CardHeader>
          <div>
            <CardTitle>Hasar Haritası</CardTitle>
            <CardDescription>
              Yalnızca gerçek GPS koordinatı olan kayıtlar gösterilir; konumlar araç konumudur ve yaklaşıktır.
            </CardDescription>
          </div>
        </CardHeader>
        <FilterBar
          value={filters}
          onChange={setFilters}
          fields={["damage_type", "priority_level", "status", "date_from", "date_to"]}
        />
      </Card>

      <div className="grid gap-6 xl:grid-cols-[minmax(0,7fr)_minmax(0,3fr)]">
        <Card padded={false} className="overflow-hidden">
          <div className="relative h-[560px]">
            {incidentsQuery.isLoading && (
              <div className="absolute inset-0 z-[500] flex items-center justify-center bg-white/70">
                <LoadingState message="Harita verisi yükleniyor..." />
              </div>
            )}
            <MapContainer center={TURKEY_CENTER} zoom={6} className="h-full w-full" scrollWheelZoom>
              <TileLayer
                attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> katkıda bulunanlar'
                url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
              />
              <FitToMarkers items={items} />
              {items.map((i) => (
                <CircleMarker
                  key={i.id}
                  center={[i.latitude, i.longitude]}
                  radius={i.id === selectedId ? 10 : 7}
                  pathOptions={{
                    color: "#FFFFFF",
                    weight: 2,
                    fillColor: PRIORITY_COLORS[i.priority_level],
                    fillOpacity: 0.9,
                  }}
                  eventHandlers={{ click: () => setSelectedId(i.id) }}
                >
                  <Popup>
                    <div className="w-48 space-y-1.5 text-xs">
                      {i.thumbnail_url && (
                        <img src={apiAssetUrl(i.thumbnail_url)} alt={`Tespit #${i.id}`} className="h-24 w-full rounded object-cover" />
                      )}
                      <p className="font-semibold">#{i.id} {DAMAGE_TYPE_LABELS[i.damage_type]}</p>
                      <p>{PRIORITY_LABELS[i.priority_level]} · {i.priority_score.toFixed(0)} puan</p>
                      <p>{formatDateTime(i.detected_at)}</p>
                      <Link to={`/detections/${i.id}`} className="font-semibold text-[#2563EB]">Detaya git</Link>
                    </div>
                  </Popup>
                </CircleMarker>
              ))}
            </MapContainer>
          </div>
        </Card>

        <div className="space-y-6">
          <Card>
            <CardHeader>
              <div>
                <CardTitle>Özet</CardTitle>
                <CardDescription>Filtrelere göre</CardDescription>
              </div>
            </CardHeader>
            {incidentsQuery.isError ? (
              <ErrorState title="Harita verisi alınamadı" message={incidentsQuery.error.message} onRetry={() => void incidentsQuery.refetch()} />
            ) : (
              <div className="space-y-3 text-sm">
                <p className="flex justify-between">
                  <span className="text-[var(--rg-text-secondary)]">Haritadaki kayıt</span>
                  <strong className="tabular-nums">{incidentsQuery.data?.total_with_gps ?? "—"}</strong>
                </p>
                {incidentsQuery.data?.truncated && (
                  <p className="text-xs text-amber-700">
                    Performans için ilk {items.length} kayıt gösteriliyor; filtreleri daraltın.
                  </p>
                )}
                <Link to={noGpsLink} className="flex items-center justify-between rounded-lg border border-[var(--rg-border)] bg-[var(--rg-bg)] px-3 py-2 hover:bg-slate-100">
                  <span className="flex items-center gap-2 text-[var(--rg-text-secondary)]">
                    <MapPinOff className="h-4 w-4" aria-hidden="true" /> GPS'siz kayıtlar
                  </span>
                  <strong className="tabular-nums">{incidentsQuery.data?.total_without_gps ?? "—"}</strong>
                </Link>
                <ul className="space-y-1.5 pt-2 text-xs" aria-label="Öncelik renk açıklaması">
                  {(Object.keys(PRIORITY_LABELS) as (keyof typeof PRIORITY_LABELS)[]).map((k) => (
                    <li key={k} className="flex items-center gap-2">
                      <span className="h-3 w-3 rounded-full" style={{ backgroundColor: PRIORITY_COLORS[k] }} aria-hidden="true" />
                      {PRIORITY_LABELS[k]}
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </Card>

          <Card>
            <CardHeader>
              <div>
                <CardTitle>Seçili Kayıt</CardTitle>
                <CardDescription>Haritada bir işaretçiye tıklayın</CardDescription>
              </div>
            </CardHeader>
            {selected ? (
              <div className="space-y-2 text-sm">
                {selected.thumbnail_url && (
                  <img src={apiAssetUrl(selected.thumbnail_url)} alt={`Tespit #${selected.id}`} className="h-36 w-full rounded-lg border border-[var(--rg-border)] object-cover" />
                )}
                <p className="font-semibold">#{selected.id} {DAMAGE_TYPE_LABELS[selected.damage_type]}</p>
                <div className="flex gap-2">
                  <PriorityBadge priority={selected.priority_level} />
                  <StatusBadge status={selected.status} />
                </div>
                <p className="text-xs text-[var(--rg-text-secondary)]">
                  {formatDateTime(selected.detected_at)} · Güven {formatPercent(selected.confidence)}
                </p>
                <Link to={`/detections/${selected.id}`} className="text-xs font-semibold text-[var(--rg-blue)] hover:underline">
                  Detay sayfasına git
                </Link>
              </div>
            ) : (
              <p className="text-sm text-[var(--rg-text-secondary)]">Seçim yok.</p>
            )}
          </Card>
        </div>
      </div>
    </div>
  );
}

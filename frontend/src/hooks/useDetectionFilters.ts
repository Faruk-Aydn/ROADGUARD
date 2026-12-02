import { useEffect, useMemo, useState } from "react";
import { useSearchParams } from "react-router-dom";

import { EMPTY_FILTERS, type FilterState } from "../lib/filters";
import { dateInputToIso } from "../lib/format";
import type { DetectionFilterParams } from "../types/detections";

const FILTER_KEYS = Object.keys(EMPTY_FILTERS) as (keyof FilterState)[];

/** Convert UI filter state into API query parameters. */
export function toApiFilters(state: FilterState, hasGps?: boolean | null): DetectionFilterParams {
  return {
    damage_type: (state.damage_type || undefined) as DetectionFilterParams["damage_type"],
    priority_level: (state.priority_level || undefined) as DetectionFilterParams["priority_level"],
    status: (state.status || undefined) as DetectionFilterParams["status"],
    date_from: dateInputToIso(state.date_from, false),
    date_to: dateInputToIso(state.date_to, true),
    min_confidence: state.min_confidence ? Number(state.min_confidence) : undefined,
    q: state.q.trim() || undefined,
    has_gps: hasGps ?? undefined,
  };
}

/**
 * Filter state persisted in the URL query string so views are shareable/bookmarkable.
 * The free-text search is debounced before it reaches the API params.
 */
export function useDetectionFilters() {
  const [searchParams, setSearchParams] = useSearchParams();

  const filters = useMemo<FilterState>(() => {
    const next = { ...EMPTY_FILTERS };
    for (const key of FILTER_KEYS) next[key] = searchParams.get(key) ?? "";
    return next;
  }, [searchParams]);

  const hasGpsRaw = searchParams.get("has_gps");
  const hasGps = hasGpsRaw === "true" ? true : hasGpsRaw === "false" ? false : null;

  const [debouncedQ, setDebouncedQ] = useState(filters.q);
  useEffect(() => {
    const timer = window.setTimeout(() => setDebouncedQ(filters.q), 300);
    return () => window.clearTimeout(timer);
  }, [filters.q]);

  const setFilters = (next: FilterState) => {
    const params = new URLSearchParams(searchParams);
    for (const key of FILTER_KEYS) {
      if (next[key]) params.set(key, next[key]);
      else params.delete(key);
    }
    params.delete("page");
    setSearchParams(params, { replace: true });
  };

  const setParam = (key: string, value: string | null) => {
    const params = new URLSearchParams(searchParams);
    if (value === null || value === "") params.delete(key);
    else params.set(key, value);
    setSearchParams(params, { replace: true });
  };

  const apiFilters = useMemo(
    () => toApiFilters({ ...filters, q: debouncedQ }, hasGps),
    [filters, debouncedQ, hasGps],
  );

  return { filters, setFilters, apiFilters, hasGps, searchParams, setParam };
}

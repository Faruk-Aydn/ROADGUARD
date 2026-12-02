export interface DistributionItem {
  key: string;
  label: string;
  value: number;
  color: string;
}

export function toDistribution(
  counts: Record<string, number>,
  labels: Record<string, string>,
  colors: Record<string, string>,
): DistributionItem[] {
  return Object.keys(labels).map((key) => ({
    key,
    label: labels[key],
    value: counts[key] ?? 0,
    color: colors[key] ?? "#64748B",
  }));
}

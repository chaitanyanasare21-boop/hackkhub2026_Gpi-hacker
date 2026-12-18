/** Color scales used by the 3D gene field, legends and scatter overlay. */

export const hexToRgb = (hex: string): [number, number, number] => {
  const h = hex.replace("#", "");
  return [
    parseInt(h.slice(0, 2), 16) / 255,
    parseInt(h.slice(2, 4), 16) / 255,
    parseInt(h.slice(4, 6), 16) / 255,
  ];
};

function sampleStops(stops: string[], t: number): [number, number, number] {
  const x = Math.max(0, Math.min(1, t)) * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(x));
  const f = x - i;
  const a = hexToRgb(stops[i]);
  const b = hexToRgb(stops[i + 1]);
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
}

/** ColorBrewer PuOr (11-class) — diverging: negative = orange/brown, positive = purple. */
export const PUOR_STOPS = [
  "#7f3b08",
  "#b35806",
  "#e08214",
  "#fdb863",
  "#fee0b6",
  "#f7f7f7",
  "#d8daeb",
  "#b2abd2",
  "#8073ac",
  "#542788",
  "#2d004b",
];

/** Viridis-like sequential scale for uncertainty magnitudes. */
export const SEQUENTIAL_STOPS = [
  "#2a1d4a",
  "#3b4a8c",
  "#2f7d9e",
  "#27a38a",
  "#7ad151",
  "#fde725",
];

export const CLUSTER_PALETTE = [
  "#8b7cf6",
  "#34d399",
  "#f59e0b",
  "#60a5fa",
  "#f472b6",
  "#a3e635",
  "#fb7185",
  "#22d3ee",
  "#c084fc",
  "#fbbf24",
  "#4ade80",
  "#93c5fd",
];

/** Diverging color for t in [-1, 1] (0 maps to the neutral midpoint). */
export function divergingRgb(t: number): [number, number, number] {
  return sampleStops(PUOR_STOPS, (Math.max(-1, Math.min(1, t)) + 1) / 2);
}

/** Sequential color for t in [0, 1]. */
export function sequentialRgb(t: number): [number, number, number] {
  return sampleStops(SEQUENTIAL_STOPS, Math.max(0, Math.min(1, t)));
}

export function rgbToCss(rgb: [number, number, number]): string {
  const c = (v: number) => Math.round(Math.max(0, Math.min(1, v)) * 255);
  return `rgb(${c(rgb[0])}, ${c(rgb[1])}, ${c(rgb[2])})`;
}

export function divergingCss(t: number): string {
  return rgbToCss(divergingRgb(t));
}

export function sequentialCss(t: number): string {
  return rgbToCss(sequentialRgb(t));
}

export function clusterCss(clusterId: number): string {
  return CLUSTER_PALETTE[clusterPaletteIndex(clusterId)];
}

function clusterPaletteIndex(clusterId: number): number {
  return ((clusterId % CLUSTER_PALETTE.length) + CLUSTER_PALETTE.length) % CLUSTER_PALETTE.length;
}

export function clusterRgb(clusterId: number): [number, number, number] {
  return hexToRgb(CLUSTER_PALETTE[clusterPaletteIndex(clusterId)]);
}

/** Legend gradient stops as a CSS linear-gradient string. */
export function legendGradient(kind: "diverging" | "sequential"): string {
  const stops = kind === "diverging" ? PUOR_STOPS : SEQUENTIAL_STOPS;
  const step = 100 / (stops.length - 1);
  return `linear-gradient(90deg, ${stops.map((c, i) => `${c} ${(i * step).toFixed(1)}%`).join(", ")})`;
}

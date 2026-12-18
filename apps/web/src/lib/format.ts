/** Presentation formatting helpers (pure display; never used to compute metrics). */

export function fmtNum(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  if (!Number.isFinite(value)) return value > 0 ? "∞" : "−∞";
  return value.toFixed(digits);
}

export function fmtSigned(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  const s = value.toFixed(digits);
  return value > 0 ? `+${s}` : s;
}

export function fmtPct(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return `${(value * 100).toFixed(digits)}%`;
}

export function fmtCI(
  ci: { mean: number; ci_low: number; ci_high: number } | null | undefined,
  kind: "num" | "pct" = "num",
  digits = 2,
): string {
  if (!ci) return "—";
  const f = kind === "pct" ? (v: number) => fmtPct(v, digits) : (v: number) => fmtNum(v, digits);
  return `${f(ci.mean)} [${f(ci.ci_low)}, ${f(ci.ci_high)}]`;
}

export function shortHash(hash: string | null | undefined, chars = 12): string {
  if (!hash) return "none";
  const body = hash.startsWith("sha256:") ? hash.slice(7) : hash;
  return body.length > chars ? `${body.slice(0, chars)}…` : body;
}

export function shortVersion(version: string | null | undefined): string {
  if (!version) return "none";
  const at = version.indexOf("@");
  return at >= 0 ? version : version;
}

export function fmtTime(iso: string | null | undefined): string {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toISOString().replace("T", " ").slice(0, 19) + "Z";
}

export function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

/** Locale-independent CSV cell quoting. */
export function csvCell(value: string | number | null | undefined): string {
  if (value === null || value === undefined) return "";
  const s = String(value);
  if (/[",\n\r]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

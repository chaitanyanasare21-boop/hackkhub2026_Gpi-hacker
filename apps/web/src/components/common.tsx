import type { ReactNode } from "react";

export type ChipKind = "predicted" | "observed" | "baseline" | "danger" | "warning" | "neutral";

const CHIP_CLASS: Record<ChipKind, string> = {
  predicted: "vcell-badge-predicted",
  observed: "vcell-badge-observed",
  baseline: "vcell-badge-baseline",
  danger: "vcell-badge-danger",
  warning: "text-accent-warning bg-accent-warning/10",
  neutral: "text-ink-300 bg-ink-700/40",
};

export function Chip({ kind, children, title }: { kind: ChipKind; children: ReactNode; title?: string }) {
  return (
    <span className={`vcell-chip ${CHIP_CLASS[kind]}`} title={title}>
      {children}
    </span>
  );
}

export function errorMessage(err: unknown): string {
  if (err instanceof Error) return err.message;
  return String(err);
}

export function ErrorBox({
  title,
  error,
  onRetry,
}: {
  title: string;
  error: unknown;
  onRetry?: () => void;
}) {
  return (
    <div
      className="vcell-panel rounded-lg p-4 text-xs text-ink-200"
      role="alert"
      data-testid="error-box"
    >
      <div className="mb-1 flex items-center gap-2">
        <Chip kind="danger">Error</Chip>
        <span className="font-semibold text-ink-100">{title}</span>
      </div>
      <div className="text-ink-300">{errorMessage(error)}</div>
      {onRetry ? (
        <button
          type="button"
          onClick={onRetry}
          className="mt-2 rounded border border-ink-500 px-2 py-1 text-[11px] text-ink-100 hover:bg-ink-700"
        >
          Retry
        </button>
      ) : null}
    </div>
  );
}

export function Spinner({ label }: { label: string }) {
  return (
    <div className="flex items-center justify-center gap-2 text-xs text-ink-300" role="status">
      <span className="inline-block h-3 w-3 animate-spin rounded-full border-2 border-ink-500 border-t-accent-predicted" />
      <span>{label}</span>
    </div>
  );
}

export function SectionTitle({ children, right }: { children: ReactNode; right?: ReactNode }) {
  return (
    <div className="mb-1.5 flex items-center justify-between gap-2">
      <div className="text-[10px] font-semibold uppercase tracking-[0.12em] text-ink-400">{children}</div>
      {right ? <div className="flex items-center gap-1">{right}</div> : null}
    </div>
  );
}

import { useEffect, useMemo, useRef, useState } from "react";
import type { KeyboardEvent } from "react";
import type { GeneSummary } from "@vcell/contracts";
import { useGenes } from "../api/queries";
import { useAppStore } from "../store/useAppStore";

/** Gene autocomplete: searches the dataset gene table and selects + focuses the match. */
export function SearchBox() {
  const datasetId = useAppStore((s) => s.datasetId);
  const query = useAppStore((s) => s.searchQuery);
  const setQuery = useAppStore((s) => s.setSearchQuery);
  const focusGene = useAppStore((s) => s.focusGene);
  const genesQuery = useGenes(datasetId);
  const [open, setOpen] = useState(false);
  const [highlight, setHighlight] = useState(0);
  const wrapRef = useRef<HTMLDivElement>(null);

  const all = genesQuery.data?.genes;

  const matches = useMemo<GeneSummary[]>(() => {
    const q = query.trim().toLowerCase();
    if (!q || !all) return [];
    const scored: { g: GeneSummary; rank: number }[] = [];
    for (const g of all) {
      const sym = g.symbol.toLowerCase();
      let rank = -1;
      if (sym === q || String(g.gene_id) === q) rank = 0;
      else if (sym.startsWith(q)) rank = 1;
      else if (sym.includes(q)) rank = 2;
      if (rank >= 0) scored.push({ g, rank });
    }
    scored.sort((a, b) => a.rank - b.rank || a.g.symbol.localeCompare(b.g.symbol));
    return scored.slice(0, 8).map((s) => s.g);
  }, [query, all]);

  useEffect(() => {
    setHighlight(0);
  }, [query]);

  useEffect(() => {
    if (!open) return;
    const onDown = (e: PointerEvent) => {
      if (wrapRef.current && !wrapRef.current.contains(e.target as Node)) setOpen(false);
    };
    window.addEventListener("pointerdown", onDown);
    return () => window.removeEventListener("pointerdown", onDown);
  }, [open]);

  const choose = (g: GeneSummary) => {
    focusGene(g.gene_id);
    setOpen(false);
  };

  const onKeyDown = (e: KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "ArrowDown") {
      e.preventDefault();
      setOpen(true);
      if (matches.length) setHighlight((h) => Math.min(matches.length - 1, h + 1));
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      setHighlight((h) => Math.max(0, h - 1));
    } else if (e.key === "Enter") {
      const pick = matches[highlight] ?? matches[0];
      if (pick) {
        e.preventDefault();
        choose(pick);
      }
    } else if (e.key === "Escape") {
      setOpen(false);
    }
  };

  return (
    <div ref={wrapRef} className="relative">
      <div className="flex items-center gap-1">
        <input
          type="text"
          role="combobox"
          aria-expanded={open && matches.length > 0}
          aria-controls="gene-search-listbox"
          aria-label="Search genes"
          data-testid="gene-search"
          value={query}
          placeholder="Search gene symbol or id…"
          onChange={(e) => {
            setQuery(e.target.value);
            setOpen(true);
          }}
          onFocus={() => setOpen(true)}
          onKeyDown={onKeyDown}
          className="w-60 !bg-ink-950/70 !py-1"
          autoComplete="off"
          spellCheck={false}
        />
        {query ? (
          <button
            type="button"
            aria-label="Clear search"
            title="Clear search"
            data-testid="gene-search-clear"
            onClick={() => {
              setQuery("");
              setOpen(false);
            }}
            className="rounded px-1.5 py-0.5 text-xs text-ink-400 hover:bg-ink-700 hover:text-ink-100"
          >
            ×
          </button>
        ) : null}
      </div>
      {open && query.trim() ? (
        <div
          id="gene-search-listbox"
          role="listbox"
          className="vcell-panel vcell-scroll absolute left-0 top-full z-50 mt-1 max-h-72 w-80 overflow-auto rounded-md py-1 shadow-xl"
        >
          {matches.length === 0 ? (
            <div className="px-3 py-2 text-[11px] text-ink-400">
              {genesQuery.isLoading ? "Loading gene table…" : "No gene matches this search."}
            </div>
          ) : (
            matches.map((g, i) => (
              <button
                key={g.gene_id}
                type="button"
                role="option"
                aria-selected={i === highlight}
                data-testid={`gene-option-${g.symbol}`}
                onMouseDown={(e) => e.preventDefault()}
                onMouseEnter={() => setHighlight(i)}
                onClick={() => choose(g)}
                className={`flex w-full items-center justify-between gap-2 px-3 py-1.5 text-left text-[11px] ${
                  i === highlight ? "bg-ink-700" : "hover:bg-ink-700/60"
                }`}
              >
                <span className="font-mono text-ink-100">{g.symbol}</span>
                <span className="text-ink-400">
                  gene #{g.gene_id} · community {g.community}
                  {g.is_hvg ? " · HVG" : ""}
                </span>
              </button>
            ))
          )}
        </div>
      ) : null}
    </div>
  );
}

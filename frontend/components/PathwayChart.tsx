"use client";

import { useState } from "react";
import type { PathwayScore } from "@/lib/types";

/**
 * Diverging bar chart of pathway enrichment.
 *
 * Form: magnitude with polarity (up vs down regulation) -> diverging bars from a
 * zero baseline. Colour carries the sign only; the direction is also written in
 * text on every row, so identity never rests on colour alone.
 */
export default function PathwayChart({ pathways }: { pathways: PathwayScore[] }) {
  const [hover, setHover] = useState<number | null>(null);
  const [asTable, setAsTable] = useState(false);

  if (!pathways.length) {
    return (
      <p className="text-xs" style={{ color: "var(--text-secondary)" }}>
        No gene set reached the minimum overlap with the measured gene space, so no enrichment is reported.
      </p>
    );
  }

  const shown = pathways.slice(0, 10);
  const max = Math.max(...shown.map((p) => Math.abs(p.z)), 1);

  return (
    <div>
      <div className="mb-3 flex items-center justify-between gap-4">
        <div className="flex items-center gap-4 text-[11px]" style={{ color: "var(--text-secondary)" }}>
          <span className="flex items-center gap-1.5">
            <span className="inline-block h-2 w-2 rounded-sm" style={{ background: "var(--div-up)" }} />
            Upregulated
          </span>
          <span className="flex items-center gap-1.5">
            <span className="inline-block h-2 w-2 rounded-sm" style={{ background: "var(--div-down)" }} />
            Downregulated
          </span>
          <span style={{ color: "var(--text-tertiary)" }}>permutation z-score, 2,000 draws</span>
        </div>
        <button
          onClick={() => setAsTable((v) => !v)}
          className="rounded border px-2 py-1 text-[11px] no-print"
          style={{ borderColor: "var(--hairline)", color: "var(--text-secondary)" }}
        >
          {asTable ? "Show chart" : "Show table"}
        </button>
      </div>

      {asTable ? (
        <div className="overflow-x-auto">
          <table className="w-full text-left text-[11px]">
            <thead style={{ color: "var(--text-tertiary)" }}>
              <tr className="border-b hairline">
                <th className="py-1.5 pr-3 font-medium">Pathway</th>
                <th className="py-1.5 pr-3 font-medium">Direction</th>
                <th className="py-1.5 pr-3 font-medium">z</th>
                <th className="py-1.5 pr-3 font-medium">p</th>
                <th className="py-1.5 pr-3 font-medium">Genes</th>
                <th className="py-1.5 font-medium">Source</th>
              </tr>
            </thead>
            <tbody>
              {pathways.map((p) => (
                <tr key={p.pathway} className="border-b hairline">
                  <td className="py-1.5 pr-3">{p.pathway}</td>
                  <td className="py-1.5 pr-3">{p.direction}</td>
                  <td className="py-1.5 pr-3 font-mono">{p.z}</td>
                  <td className="py-1.5 pr-3 font-mono">{p.p_value}</td>
                  <td className="py-1.5 pr-3 font-mono">
                    {p.genes_measured}/{p.genes_in_set}
                  </td>
                  <td className="py-1.5" style={{ color: "var(--text-tertiary)" }}>
                    {p.source}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <div className="relative space-y-2">
          {shown.map((p, i) => {
            const pct = (Math.abs(p.z) / max) * 50;
            const up = p.direction === "up";
            return (
              <div
                key={p.pathway}
                className="group relative"
                onMouseEnter={() => setHover(i)}
                onMouseLeave={() => setHover(null)}
              >
                <div className="mb-1 flex items-baseline justify-between gap-3">
                  <span className="truncate text-[11px]" style={{ color: "var(--text-secondary)" }}>
                    {p.pathway}
                  </span>
                  <span className="shrink-0 font-mono text-[11px]" style={{ color: "var(--text-tertiary)" }}>
                    z={p.z} · p={p.p_value}
                  </span>
                </div>
                <div className="relative h-3.5 w-full rounded-sm" style={{ background: "var(--surface-2)" }}>
                  {/* zero baseline */}
                  <div
                    className="absolute inset-y-0 left-1/2 w-px"
                    style={{ background: "var(--div-mid)" }}
                    aria-hidden
                  />
                  <div
                    className="absolute inset-y-0"
                    style={{
                      background: up ? "var(--div-up)" : "var(--div-down)",
                      left: up ? "50%" : `${50 - pct}%`,
                      width: `${pct}%`,
                      borderRadius: up ? "0 4px 4px 0" : "4px 0 0 4px",
                      // 2px surface gap keeps the fill off the baseline rule
                      marginLeft: up ? 1 : 0,
                      marginRight: up ? 0 : 1,
                      opacity: hover === null || hover === i ? 1 : 0.5,
                      transition: "opacity 120ms",
                    }}
                  />
                </div>

                {hover === i && (
                  <div
                    className="absolute left-0 top-full z-10 mt-1 w-80 animate-slideIn rounded-md border p-2.5 text-[11px] shadow-xl no-print"
                    style={{
                      background: "var(--surface-3)",
                      borderColor: "var(--hairline)",
                      color: "var(--text-secondary)",
                    }}
                  >
                    <div className="mb-1 font-medium" style={{ color: "var(--text-primary)" }}>
                      {p.pathway}
                    </div>
                    <div>
                      {p.direction === "up" ? "Upregulated" : "Downregulated"} · signed mean rank {p.score} · z {p.z} ·
                      p {p.p_value}
                    </div>
                    <div className="mt-1">
                      {p.genes_measured} of {p.genes_in_set} set genes measured
                    </div>
                    <div className="mt-1">
                      Leading edge: <span className="font-mono">{p.leading_edge.join(", ")}</span>
                    </div>
                    <div className="mt-1" style={{ color: "var(--text-tertiary)" }}>
                      {p.source}
                    </div>
                  </div>
                )}
              </div>
            );
          })}
          {pathways.length > shown.length && (
            <p className="pt-1 text-[11px]" style={{ color: "var(--text-tertiary)" }}>
              {pathways.length - shown.length} further gene sets scored — open the table view.
            </p>
          )}
        </div>
      )}
    </div>
  );
}

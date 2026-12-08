"use client";

import { useEffect, useRef } from "react";
import type { TraceEvent } from "@/lib/types";

const PIPELINE_STEPS = [
  { key: "cellgemma", label: "CellGemma transcriptional prediction" },
  { key: "search_europe_pmc", label: "Europe PMC literature query" },
  { key: "search_clinical_trials", label: "ClinicalTrials.gov history" },
  { key: "query_opentargets_chembl", label: "Open Targets / ChEMBL targets and safety" },
  { key: "trial_whitespace", label: "Trial and IP whitespace" },
  { key: "synthesis", label: "Synthesis and citation integrity check" },
];

function stepState(events: TraceEvent[], key: string): "done" | "active" | "idle" {
  let active = false;
  for (const e of events) {
    if (key === "cellgemma") {
      if (e.type === "step" && e.step === "cellgemma") active = true;
      if (e.type === "screen") return "done";
    } else if (key === "synthesis") {
      if (e.type === "step" && e.step === "synthesis") return "done";
    } else {
      if (e.type === "tool_result" && e.tool === key) return "done";
      if (e.type === "tool_call" && e.tool === key) active = true;
    }
  }
  return active ? "active" : "idle";
}

export default function TracePanel({ events, running }: { events: TraceEvent[]; running: boolean }) {
  const endRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [events.length]);

  return (
    <section
      className="flex h-full min-h-[420px] flex-col rounded-lg border print-plain"
      style={{ background: "var(--surface-1)", borderColor: "var(--hairline)" }}
    >
      <header className="flex items-center justify-between border-b px-4 py-3 hairline">
        <h2 className="text-sm font-semibold">Live agent trace</h2>
        <span className="text-[11px]" style={{ color: "var(--text-tertiary)" }}>
          {running ? "running…" : `${events.length} events`}
        </span>
      </header>

      <ol className="grid gap-1.5 border-b px-4 py-3 hairline">
        {PIPELINE_STEPS.map((s, i) => {
          const st = stepState(events, s.key);
          const colour =
            st === "done" ? "var(--status-good)" : st === "active" ? "var(--status-warning)" : "var(--text-tertiary)";
          return (
            <li key={s.key} className="flex items-center gap-2 text-[11px]">
              <span className="w-4 text-right font-mono" style={{ color: "var(--text-tertiary)" }}>
                {i + 1}
              </span>
              <span aria-hidden className={st === "active" ? "animate-pulseDot" : ""} style={{ color: colour }}>
                {st === "done" ? "✓" : st === "active" ? "◍" : "○"}
              </span>
              <span style={{ color: st === "idle" ? "var(--text-tertiary)" : "var(--text-secondary)" }}>
                {s.label}
              </span>
            </li>
          );
        })}
      </ol>

      <div className="scroll-thin flex-1 overflow-y-auto px-4 py-3">
        {events.length === 0 && (
          <p className="text-xs" style={{ color: "var(--text-tertiary)" }}>
            Pick a benchmark preset or enter a compound, then run the triage. Every step the pipeline takes appears
            here as it happens.
          </p>
        )}

        <ul className="space-y-2.5">
          {events.map((e, i) => (
            <li key={i} className="animate-slideIn text-[11px] leading-relaxed">
              {e.type === "step" && (
                <div>
                  <span className="font-medium" style={{ color: "var(--text-primary)" }}>
                    {e.label}
                  </span>
                  {e.detail && (
                    <div className="font-mono" style={{ color: "var(--text-tertiary)" }}>
                      {e.detail}
                    </div>
                  )}
                </div>
              )}

              {e.type === "reasoning" && (
                <div
                  className="rounded border-l-2 pl-2.5"
                  style={{ borderColor: "var(--div-down)", color: "var(--text-secondary)" }}
                >
                  {e.text}
                </div>
              )}

              {e.type === "tool_call" && (
                <div>
                  <span style={{ color: "var(--div-down)" }}>→ {e.label}</span>
                  <div className="font-mono break-all" style={{ color: "var(--text-tertiary)" }}>
                    {JSON.stringify(e.input)}
                  </div>
                </div>
              )}

              {e.type === "tool_result" && (
                <div className="font-mono" style={{ color: "var(--text-secondary)" }}>
                  ← {e.tool} · {e.duration_s}s · {e.digest}
                </div>
              )}

              {e.type === "screen" && (
                <div style={{ color: "var(--text-secondary)" }}>
                  CellGemma returned {e.screen.n_genes_called} called genes in {e.screen.runtime_s ?? "—"}s (
                  {e.screen.mode === "CACHED_REPLAY" ? "recorded run replayed" : "live GPU"}).
                </div>
              )}

              {e.type === "error" && (
                <div style={{ color: "var(--status-critical)" }}>✕ {e.message}</div>
              )}
            </li>
          ))}
        </ul>
        <div ref={endRef} />
      </div>
    </section>
  );
}

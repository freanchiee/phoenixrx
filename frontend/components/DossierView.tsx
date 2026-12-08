"use client";

import { citationUrl } from "@/lib/api";
import type { Citation, Dossier, ScreenResult } from "@/lib/types";
import PathwayChart from "./PathwayChart";

const REC_STATUS: Record<Dossier["recommendation"], { colour: string; icon: string; label: string }> = {
  GO: { colour: "var(--status-good)", icon: "✓", label: "GO" },
  CONDITIONAL_GO: { colour: "var(--status-warning)", icon: "!", label: "CONDITIONAL GO" },
  NO_GO: { colour: "var(--status-critical)", icon: "✕", label: "NO GO" },
};

const RISK_STATUS: Record<Dossier["safety_risk_level"], { colour: string; icon: string }> = {
  LOW: { colour: "var(--status-good)", icon: "✓" },
  MODERATE: { colour: "var(--status-warning)", icon: "!" },
  HIGH: { colour: "var(--status-critical)", icon: "✕" },
  UNKNOWN: { colour: "var(--text-tertiary)", icon: "?" },
};

const EVIDENCE_STATUS: Record<Dossier["evidence_status"], { colour: string; icon: string }> = {
  SUPPORTED: { colour: "var(--status-good)", icon: "✓" },
  MIXED: { colour: "var(--status-warning)", icon: "!" },
  CONTRADICTED: { colour: "var(--status-critical)", icon: "✕" },
  NOVEL_UNVERIFIED: { colour: "var(--status-serious)", icon: "?" },
};

function Tile({
  label,
  value,
  sub,
  colour,
  icon,
}: {
  label: string;
  value: string;
  sub?: string;
  colour?: string;
  icon?: string;
}) {
  return (
    <div
      className="rounded-lg border p-3 print-plain print-break"
      style={{ background: "var(--surface-2)", borderColor: "var(--hairline)" }}
    >
      <div className="text-[10px] uppercase tracking-wider" style={{ color: "var(--text-tertiary)" }}>
        {label}
      </div>
      <div className="mt-1 flex items-baseline gap-1.5">
        {icon && (
          <span aria-hidden className="text-sm" style={{ color: colour ?? "var(--text-primary)" }}>
            {icon}
          </span>
        )}
        <span
          className="text-[15px] font-semibold leading-tight"
          style={{ color: colour ?? "var(--text-primary)" }}
        >
          {value}
        </span>
      </div>
      {sub && (
        <div className="mt-1 text-[11px]" style={{ color: "var(--text-secondary)" }}>
          {sub}
        </div>
      )}
    </div>
  );
}

function Panel({
  title,
  children,
  aside,
}: {
  title: string;
  children: React.ReactNode;
  aside?: React.ReactNode;
}) {
  return (
    <section
      className="rounded-lg border p-4 print-plain print-break"
      style={{ background: "var(--surface-1)", borderColor: "var(--hairline)" }}
    >
      <div className="mb-3 flex items-center justify-between gap-3">
        <h3 className="text-sm font-semibold">{title}</h3>
        {aside}
      </div>
      {children}
    </section>
  );
}

function CitationCard({ c, tone }: { c: Citation; tone: "support" | "risk" | "rejected" }) {
  const accent =
    tone === "support" ? "var(--div-down)" : tone === "risk" ? "var(--status-serious)" : "var(--status-critical)";
  const claim = c.claim_supported ?? c.risk_or_contradiction ?? c.reason ?? "";
  const href = citationUrl(c.id_type, c.id, c.url);
  return (
    <a
      href={href}
      target="_blank"
      rel="noopener noreferrer"
      className="block rounded-md border p-2.5 transition hover:brightness-110 print-plain print-break"
      style={{ background: "var(--surface-2)", borderColor: "var(--hairline)", borderLeft: `2px solid ${accent}` }}
    >
      <div className="flex items-center gap-2">
        <span
          className="rounded px-1.5 py-0.5 font-mono text-[10px]"
          style={{ background: "var(--surface-3)", color: accent }}
        >
          {c.id_type}
        </span>
        <span className="font-mono text-[11px]" style={{ color: "var(--text-secondary)" }}>
          {c.id}
        </span>
        {c.year && (
          <span className="text-[11px]" style={{ color: "var(--text-tertiary)" }}>
            {c.year}
          </span>
        )}
      </div>
      {c.title && (
        <div className="mt-1 text-[11px] leading-snug" style={{ color: "var(--text-primary)" }}>
          {c.title}
        </div>
      )}
      {claim && (
        <div className="mt-1 text-[11px] leading-snug" style={{ color: "var(--text-secondary)" }}>
          {claim}
        </div>
      )}
    </a>
  );
}

function GeneChips({ genes, tone }: { genes: { gene: string; lfc: number }[]; tone: "up" | "down" }) {
  const colour = tone === "up" ? "var(--div-up)" : "var(--div-down)";
  if (!genes.length) {
    return (
      <p className="text-[11px]" style={{ color: "var(--text-tertiary)" }}>
        none called
      </p>
    );
  }
  return (
    <div className="flex flex-wrap gap-1.5">
      {genes.slice(0, 18).map((g) => (
        <span
          key={g.gene}
          className="rounded px-1.5 py-0.5 font-mono text-[10px]"
          style={{ background: "var(--surface-3)", color: "var(--text-secondary)", borderLeft: `2px solid ${colour}` }}
          title={`log fold change ${g.lfc}`}
        >
          {g.gene} <span style={{ color: "var(--text-tertiary)" }}>{g.lfc > 0 ? "+" : ""}{g.lfc}</span>
        </span>
      ))}
    </div>
  );
}

export default function DossierView({
  dossier,
  screen,
}: {
  dossier: Dossier | null;
  screen: ScreenResult | null;
}) {
  if (!screen && !dossier) return null;

  const rec = dossier ? REC_STATUS[dossier.recommendation] : null;
  const risk = dossier ? RISK_STATUS[dossier.safety_risk_level] : null;
  const ev = dossier ? EVIDENCE_STATUS[dossier.evidence_status] : null;
  const rev = screen?.reversal;

  function download() {
    const payload = {
      generated_at: new Date().toISOString(),
      app: "PhoenixRx",
      disclaimer:
        "Research triage output. The in-silico prediction comes from an unvalidated research model and is a hypothesis generator, not evidence of efficacy. Not for clinical use.",
      case: screen
        ? {
            compound_name: screen.compound_name,
            smiles_or_id: screen.smiles_or_id,
            target_disease: screen.target_disease,
            cell_context: screen.cell_context,
            concentration: screen.concentration,
          }
        : null,
      cellgemma: screen,
      dossier,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `phoenixrx_dossier_${(screen?.compound_name ?? "case").replace(/\s+/g, "_").toLowerCase()}_${
      new Date().toISOString().slice(0, 10)
    }.json`;
    a.click();
    URL.revokeObjectURL(a.href);
  }

  return (
    <div className="space-y-4">
      {dossier && rec && ev && risk && (
        <section
          className="rounded-lg border p-4 print-plain print-break"
          style={{ background: "var(--surface-1)", borderColor: "var(--hairline)" }}
        >
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div className="min-w-0 flex-1">
              <div className="flex items-center gap-2">
                <span
                  className="rounded-md px-2 py-1 text-xs font-bold tracking-wide"
                  style={{ background: "var(--surface-3)", color: rec.colour }}
                >
                  <span aria-hidden>{rec.icon}</span> {rec.label}
                </span>
                <span className="text-[11px]" style={{ color: "var(--text-tertiary)" }}>
                  {screen?.compound_name} → {screen?.target_disease}
                </span>
              </div>
              <p className="mt-2 max-w-3xl text-sm leading-relaxed" style={{ color: "var(--text-primary)" }}>
                {dossier.headline}
              </p>
            </div>
            <div className="flex gap-2 no-print">
              <button
                onClick={download}
                className="rounded-md border px-3 py-2 text-xs font-medium"
                style={{ background: "var(--surface-3)", borderColor: "var(--hairline)" }}
              >
                Download audit-ready dossier (JSON)
              </button>
              <button
                onClick={() => window.print()}
                className="rounded-md border px-3 py-2 text-xs font-medium"
                style={{ borderColor: "var(--hairline)", color: "var(--text-secondary)" }}
              >
                Print / PDF
              </button>
            </div>
          </div>

          <div className="mt-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
            <Tile
              label="Cellular score"
              value={rev?.cellular_score != null ? String(rev.cellular_score) : "withheld"}
              sub={
                rev?.status === "SCORED"
                  ? `reversal ${rev.reversal_score} · z ${rev.z} · p ${rev.p_value}`
                  : rev?.note ?? "no curated disease signature"
              }
              colour={rev?.cellular_score == null ? "var(--text-tertiary)" : undefined}
            />
            <Tile label="Evidence score" value={String(dossier.evidence_score)} sub="0–100, agent-assigned" />
            <Tile
              label="Evidence status"
              value={dossier.evidence_status.replace(/_/g, " ")}
              colour={ev.colour}
              icon={ev.icon}
            />
            <Tile
              label="Safety risk"
              value={dossier.safety_risk_level}
              colour={risk.colour}
              icon={risk.icon}
              sub={dossier.safety_rationale.slice(0, 110)}
            />
            <Tile
              label="Trial / IP whitespace"
              value={dossier.ip_trial_whitespace.replace(/_/g, " ")}
              sub={dossier.whitespace_rationale.slice(0, 110)}
            />
          </div>

          <div
            className="mt-3 rounded-md border px-3 py-2 text-[11px]"
            style={{
              background: "var(--surface-2)",
              borderColor:
                dossier.citation_integrity === "PASSED" ? "var(--status-good)" : "var(--status-critical)",
              color: "var(--text-secondary)",
            }}
          >
            <strong
              style={{
                color: dossier.citation_integrity === "PASSED" ? "var(--status-good)" : "var(--status-critical)",
              }}
            >
              <span aria-hidden>{dossier.citation_integrity === "PASSED" ? "✓" : "✕"}</span> Citation integrity:{" "}
              {dossier.citation_integrity}
            </strong>{" "}
            {dossier.citation_integrity_note}
          </div>
        </section>
      )}

      {screen && (
        <div className="grid gap-4 lg:grid-cols-2">
          <Panel
            title="Pathway perturbation"
            aside={
              <span className="text-[11px]" style={{ color: "var(--text-tertiary)" }}>
                {screen.model} · {screen.dataset}
              </span>
            }
          >
            <PathwayChart pathways={screen.pathways} />
          </Panel>

          <Panel
            title="Target gene signature"
            aside={
              <span className="text-[11px]" style={{ color: "var(--text-tertiary)" }}>
                {screen.n_genes_called} genes called
              </span>
            }
          >
            <div className="space-y-3">
              <div>
                <div className="mb-1.5 text-[10px] uppercase tracking-wider" style={{ color: "var(--div-up)" }}>
                  Upregulated
                </div>
                <GeneChips genes={screen.top_upregulated} tone="up" />
              </div>
              <div>
                <div className="mb-1.5 text-[10px] uppercase tracking-wider" style={{ color: "var(--div-down)" }}>
                  Downregulated
                </div>
                <GeneChips genes={screen.top_downregulated} tone="down" />
              </div>
              {screen.cell_context_warning && (
                <div
                  className="rounded border px-2.5 py-2 text-[11px]"
                  style={{ borderColor: "var(--status-warning)", color: "var(--text-secondary)" }}
                >
                  <strong style={{ color: "var(--status-warning)" }}>
                    <span aria-hidden>!</span> Cell context
                  </strong>{" "}
                  {screen.cell_context_warning}
                </div>
              )}
              <div
                className="rounded border px-2.5 py-2 text-[11px]"
                style={{ borderColor: "var(--hairline)", color: "var(--text-tertiary)" }}
              >
                Simulated in {screen.cell_line_simulated ?? "an unspecified line"}
                {screen.cell_line_id ? ` (${screen.cell_line_id})` : ""}
                {screen.control_cell_id ? `, control cell ${screen.control_cell_id}` : ""}.{" "}
                {screen.mode === "CACHED_REPLAY"
                  ? `Replay of a live GPU run recorded ${screen.replay_provenance?.recorded_at}. No values were synthesised.`
                  : `Live GPU run, ${screen.generated_at}, ${screen.runtime_s}s.`}{" "}
                {screen.caveat}
              </div>
            </div>
          </Panel>
        </div>
      )}

      {dossier && (
        <>
          <Panel title="Mechanistic hypothesis">
            <p className="whitespace-pre-line text-xs leading-relaxed" style={{ color: "var(--text-secondary)" }}>
              {dossier.mechanistic_hypothesis}
            </p>
            {dossier.key_uncertainties?.length ? (
              <ul className="mt-3 space-y-1">
                {dossier.key_uncertainties.map((u, i) => (
                  <li key={i} className="flex gap-2 text-[11px]" style={{ color: "var(--text-tertiary)" }}>
                    <span aria-hidden>·</span>
                    {u}
                  </li>
                ))}
              </ul>
            ) : null}
          </Panel>

          <div className="grid gap-4 lg:grid-cols-2">
            <Panel
              title="Supporting citations"
              aside={
                <span className="text-[11px]" style={{ color: "var(--text-tertiary)" }}>
                  {dossier.supporting_citations.length} records
                </span>
              }
            >
              {dossier.supporting_citations.length ? (
                <div className="space-y-2">
                  {dossier.supporting_citations.map((c, i) => (
                    <CitationCard key={`${c.id}-${i}`} c={c} tone="support" />
                  ))}
                </div>
              ) : (
                <p className="text-[11px]" style={{ color: "var(--text-tertiary)" }}>
                  No supporting record was returned by the live APIs. The hypothesis stands as
                  NOVEL_UNVERIFIED.
                </p>
              )}
            </Panel>

            <Panel
              title="Contradicting and risk citations"
              aside={
                <span className="text-[11px]" style={{ color: "var(--text-tertiary)" }}>
                  {dossier.contradicting_or_risk_citations.length} records
                </span>
              }
            >
              {dossier.contradicting_or_risk_citations.length ? (
                <div className="space-y-2">
                  {dossier.contradicting_or_risk_citations.map((c, i) => (
                    <CitationCard key={`${c.id}-${i}`} c={c} tone="risk" />
                  ))}
                </div>
              ) : (
                <p className="text-[11px]" style={{ color: "var(--text-tertiary)" }}>
                  No contradicting or safety record was returned. Absence of a record is not evidence of safety.
                </p>
              )}
            </Panel>
          </div>

          {dossier.rejected_unverifiable_citations?.length ? (
            <Panel title="Rejected by the citation gate">
              <p className="mb-2 text-[11px]" style={{ color: "var(--status-critical)" }}>
                These identifiers appeared in the agent&apos;s draft but matched nothing any tool returned, so they
                were removed before the dossier was shown.
              </p>
              <div className="space-y-2">
                {dossier.rejected_unverifiable_citations.map((c, i) => (
                  <CitationCard key={`${c.id}-rej-${i}`} c={c} tone="rejected" />
                ))}
              </div>
            </Panel>
          ) : null}

          <Panel title="Recommended wet-lab validation">
            <dl className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
              {(
                [
                  ["Assay", dossier.recommended_wet_lab_assay.assay],
                  ["Cell system", dossier.recommended_wet_lab_assay.cell_system],
                  ["Readout", dossier.recommended_wet_lab_assay.readout],
                  ["Positive control", dossier.recommended_wet_lab_assay.positive_control],
                  ["Negative control", dossier.recommended_wet_lab_assay.negative_control],
                  ["Concentration range", dossier.recommended_wet_lab_assay.concentration_range],
                  ["Timeline", dossier.recommended_wet_lab_assay.estimated_timeline],
                  ["Decision rule", dossier.recommended_wet_lab_assay.decision_rule],
                ] as [string, string | undefined][]
              )
                .filter(([, v]) => v)
                .map(([k, v]) => (
                  <div key={k}>
                    <dt className="text-[10px] uppercase tracking-wider" style={{ color: "var(--text-tertiary)" }}>
                      {k}
                    </dt>
                    <dd className="mt-0.5 text-[11px] leading-snug" style={{ color: "var(--text-secondary)" }}>
                      {v}
                    </dd>
                  </div>
                ))}
            </dl>
          </Panel>

          <Panel
            title="Audit log"
            aside={
              <span className="text-[11px]" style={{ color: "var(--text-tertiary)" }}>
                {dossier.agent_model} · {dossier.identifiers_seen_in_tool_results.length} identifiers returned by APIs
              </span>
            }
          >
            <div className="overflow-x-auto">
              <table className="w-full text-left text-[11px]">
                <thead style={{ color: "var(--text-tertiary)" }}>
                  <tr className="border-b hairline">
                    <th className="py-1.5 pr-3 font-medium">Step</th>
                    <th className="py-1.5 pr-3 font-medium">Turn</th>
                    <th className="py-1.5 pr-3 font-medium">Seconds</th>
                    <th className="py-1.5 pr-3 font-medium">OK</th>
                    <th className="py-1.5 font-medium">Result</th>
                  </tr>
                </thead>
                <tbody>
                  {dossier.audit_log.map((a, i) => (
                    <tr key={i} className="border-b hairline">
                      <td className="py-1.5 pr-3 font-mono">{a.step}</td>
                      <td className="py-1.5 pr-3 font-mono">{a.turn}</td>
                      <td className="py-1.5 pr-3 font-mono">{a.duration_s ?? a.elapsed_s ?? "—"}</td>
                      <td className="py-1.5 pr-3">
                        {a.ok === undefined ? (
                          "—"
                        ) : (
                          <span style={{ color: a.ok ? "var(--status-good)" : "var(--status-critical)" }}>
                            {a.ok ? "✓ ok" : "✕ error"}
                          </span>
                        )}
                      </td>
                      <td className="py-1.5" style={{ color: "var(--text-secondary)" }}>
                        {a.result_digest ?? a.citation_integrity ?? ""}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Panel>
        </>
      )}
    </div>
  );
}

export type RunMode = "live" | "replay";

export interface Preset {
  id: string;
  label: string;
  kind: string;
  why: string;
  compound_name: string;
  smiles_or_id: string;
  target_disease: string;
  cell_context: string;
  concentration: string;
}

export interface Health {
  status: string;
  service: string;
  version: string;
  uptime_s: number;
  gpu: { available: boolean; name?: string; total_gb?: number; free_gb?: number; reason?: string; torch?: string };
  model: {
    id: string;
    loaded: boolean;
    load_error: string | null;
    dataset_default: string;
    decoders_loaded: string[];
  };
  agent: { claude_model: string; api_key_present: boolean };
  evidence_apis: string[];
  disease_signatures_available: string[];
  cached_runs: number;
  api_ready: boolean;
}

export interface GeneDelta {
  gene: string;
  lfc: number;
}

export interface PathwayScore {
  pathway: string;
  source: string;
  direction: "up" | "down";
  score: number;
  z: number;
  p_value: number;
  genes_measured: number;
  genes_in_set: number;
  leading_edge: string[];
}

export interface Reversal {
  disease: string;
  signature_matched: string | null;
  signature_source: string;
  status: "SCORED" | "NO_SIGNATURE";
  connectivity?: number;
  reversal_score?: number;
  z?: number;
  p_value?: number;
  cellular_score: number | null;
  interpretation?: string;
  note?: string;
  genes_up_measured?: number;
  genes_down_measured?: number;
}

export interface ScreenResult {
  mode: "LIVE_GPU" | "CACHED_REPLAY";
  model: string;
  dataset: string;
  generated_at: string;
  compound_name: string;
  smiles_or_id: string | null;
  target_disease: string;
  cell_context: string | null;
  cell_line_simulated: string | null;
  cell_line_id: string | null;
  cell_context_requested: string | null;
  cell_context_warning: string | null;
  control_cell_id: string | null;
  used_model_prompt_sentence: boolean;
  concentration: string;
  runtime_s?: number;
  n_genes_called: number;
  raw_model_output_head: string;
  top_upregulated: GeneDelta[];
  top_downregulated: GeneDelta[];
  pathways: PathwayScore[];
  reversal: Reversal;
  cache_key: string;
  caveat: string;
  replay_provenance?: { recorded_at: string; recorded_mode: string; recorded_model: string; note: string };
}

export interface Citation {
  id: string;
  id_type: "PMID" | "PMCID" | "DOI" | "NCT" | "CHEMBL";
  title?: string;
  year?: string;
  claim_supported?: string;
  risk_or_contradiction?: string;
  url?: string;
  rejected_from?: string;
  reason?: string;
}

export interface Assay {
  assay: string;
  cell_system: string;
  readout: string;
  positive_control?: string;
  negative_control?: string;
  concentration_range?: string;
  decision_rule: string;
  estimated_timeline?: string;
}

export interface AuditEntry {
  step: string;
  turn: number;
  input?: Record<string, unknown>;
  duration_s?: number;
  ok?: boolean;
  result_digest?: string;
  elapsed_s?: number;
  citation_integrity?: string;
}

export interface Dossier {
  recommendation: "GO" | "CONDITIONAL_GO" | "NO_GO";
  headline: string;
  evidence_score: number;
  evidence_status: "SUPPORTED" | "MIXED" | "CONTRADICTED" | "NOVEL_UNVERIFIED";
  safety_risk_level: "LOW" | "MODERATE" | "HIGH" | "UNKNOWN";
  safety_rationale: string;
  ip_trial_whitespace: "OPEN_WHITESPACE" | "SPARSE_PRIOR_ART" | "CROWDED" | "UNKNOWN";
  whitespace_rationale: string;
  mechanistic_hypothesis: string;
  supporting_citations: Citation[];
  contradicting_or_risk_citations: Citation[];
  rejected_unverifiable_citations: Citation[];
  recommended_wet_lab_assay: Assay;
  key_uncertainties?: string[];
  citation_integrity: "PASSED" | "FAILED" | "NO_CITATIONS";
  citation_integrity_note: string;
  audit_log: AuditEntry[];
  agent_model: string;
  identifiers_seen_in_tool_results: string[];
}

export type TraceEvent =
  | { type: "open"; stage: string }
  | { type: "step"; step: string; label: string; detail?: string }
  | { type: "reasoning"; turn: number; text: string }
  | { type: "tool_call"; turn: number; tool: string; input: Record<string, unknown>; label: string }
  | { type: "tool_result"; turn: number; tool: string; duration_s: number; digest: string; ids_known: number }
  | { type: "screen"; screen: ScreenResult }
  | { type: "dossier"; dossier: Dossier }
  | { type: "error"; message: string; stop_reason?: string }
  | { type: "done" };

export interface ScreenRequestBody {
  compound_name: string;
  smiles_or_id: string | null;
  target_disease: string;
  cell_context: string | null;
  concentration: string;
  dataset?: string;
  mode: RunMode;
}

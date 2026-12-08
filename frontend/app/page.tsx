"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import ConnectionBar from "@/components/ConnectionBar";
import DossierView from "@/components/DossierView";
import TracePanel from "@/components/TracePanel";
import { getHealth, getPresets, normaliseBase, streamPipeline } from "@/lib/api";
import type { Dossier, Health, Preset, RunMode, ScreenResult, TraceEvent } from "@/lib/types";

const STORAGE_KEY = "phoenixrx.backend_url";

// Set NEXT_PUBLIC_BACKEND_URL to your deployed Modal URL and the app connects
// on load with nothing to paste. Left unset, the connection bar is the way in.
const DEFAULT_BACKEND = process.env.NEXT_PUBLIC_BACKEND_URL ?? "";

interface FormState {
  compound_name: string;
  smiles_or_id: string;
  target_disease: string;
  cell_context: string;
  concentration: string;
}

const EMPTY_FORM: FormState = {
  compound_name: "",
  smiles_or_id: "",
  target_disease: "",
  cell_context: "",
  concentration: "1.0 uM",
};

export default function Page() {
  const [url, setUrl] = useState("");
  const [health, setHealth] = useState<Health | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [checking, setChecking] = useState(false);
  const [mode, setMode] = useState<RunMode>("live");

  const [presets, setPresets] = useState<Preset[]>([]);
  const [activePreset, setActivePreset] = useState<string | null>(null);
  const [form, setForm] = useState<FormState>(EMPTY_FORM);

  const [events, setEvents] = useState<TraceEvent[]>([]);
  const [screen, setScreen] = useState<ScreenResult | null>(null);
  const [dossier, setDossier] = useState<Dossier | null>(null);
  const [running, setRunning] = useState(false);
  const [runError, setRunError] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const autoConnected = useRef(false);

  useEffect(() => {
    const start = window.localStorage.getItem(STORAGE_KEY) || DEFAULT_BACKEND;
    if (start) setUrl(start);
  }, []);

  const connect = useCallback(
    async (candidate?: string) => {
      const base = normaliseBase(candidate ?? url);
      if (!base) return;
      setChecking(true);
      setHealthError(null);
      try {
        const h = await getHealth(base);
        setHealth(h);
        window.localStorage.setItem(STORAGE_KEY, base);
        try {
          setPresets(await getPresets(base));
        } catch {
          /* presets are optional */
        }
      } catch (e) {
        setHealth(null);
        setHealthError(e instanceof Error ? e.message : String(e));
      } finally {
        setChecking(false);
      }
    },
    [url],
  );

  // Connect once on load when a URL is already known.
  useEffect(() => {
    if (autoConnected.current || !url || health) return;
    autoConnected.current = true;
    void connect(url);
  }, [url, health, connect]);

  // Poll health while connected so the indicator reflects a dropped tunnel.
  useEffect(() => {
    if (!health) return;
    const base = normaliseBase(url);
    const id = window.setInterval(async () => {
      try {
        setHealth(await getHealth(base));
        setHealthError(null);
      } catch (e) {
        setHealthError(e instanceof Error ? e.message : String(e));
      }
    }, 20000);
    return () => window.clearInterval(id);
  }, [health, url]);

  function applyPreset(p: Preset) {
    setActivePreset(p.id);
    setForm({
      compound_name: p.compound_name,
      smiles_or_id: p.smiles_or_id ?? "",
      target_disease: p.target_disease,
      cell_context: p.cell_context ?? "",
      concentration: p.concentration ?? "1.0 uM",
    });
  }

  async function run() {
    const base = normaliseBase(url);
    if (!base || !form.compound_name.trim() || !form.target_disease.trim()) return;

    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setRunning(true);
    setRunError(null);
    setEvents([]);
    setScreen(null);
    setDossier(null);

    try {
      for await (const ev of streamPipeline(
        base,
        {
          compound_name: form.compound_name.trim(),
          smiles_or_id: form.smiles_or_id.trim() || null,
          target_disease: form.target_disease.trim(),
          cell_context: form.cell_context.trim() || null,
          concentration: form.concentration.trim() || "1.0 uM",
          mode,
        },
        controller.signal,
      )) {
        if (ev.type === "done") break;
        setEvents((prev) => [...prev, ev]);
        if (ev.type === "screen") setScreen(ev.screen);
        if (ev.type === "dossier") setDossier(ev.dossier);
        if (ev.type === "error") setRunError(ev.message);
      }
    } catch (e) {
      if (!controller.signal.aborted) setRunError(e instanceof Error ? e.message : String(e));
    } finally {
      setRunning(false);
    }
  }

  function stop() {
    abortRef.current?.abort();
    setRunning(false);
  }

  const canRun = Boolean(health) && !running && form.compound_name.trim() && form.target_disease.trim();

  return (
    <main>
      <ConnectionBar
        url={url}
        onUrlChange={setUrl}
        onConnect={() => connect()}
        checking={checking}
        health={health}
        error={healthError}
        mode={mode}
        onModeChange={setMode}
      />

      <div className="mx-auto max-w-[1600px] px-6 py-6">
        <header className="mb-6 no-print">
          <h1 className="text-xl font-semibold tracking-tight">Drug repurposing triage</h1>
          <p className="mt-1 max-w-3xl text-xs leading-relaxed" style={{ color: "var(--text-secondary)" }}>
            In-silico cellular perturbation prediction from{" "}
            <span className="font-mono">google/cellgemma-e4b</span>, triaged by a Claude tool-use agent against live
            Europe PMC, ClinicalTrials.gov, Open Targets and ChEMBL records. Every claim in the dossier carries an
            identifier the APIs actually returned; anything that does not is stripped before you see it.
          </p>
        </header>

        {/* Benchmark presets */}
        <section className="mb-6 no-print">
          <div className="mb-2 flex items-baseline justify-between">
            <h2 className="text-sm font-semibold">Benchmark presets</h2>
            {!presets.length && (
              <span className="text-[11px]" style={{ color: "var(--text-tertiary)" }}>
                connect to the backend to load cases
              </span>
            )}
          </div>
          <div className="grid gap-2 md:grid-cols-2 xl:grid-cols-3">
            {presets.map((p) => {
              const active = activePreset === p.id;
              const kindColour =
                p.kind === "negative_control"
                  ? "var(--status-serious)"
                  : p.kind === "shelved_phase_ii"
                    ? "var(--status-warning)"
                    : p.kind.startsWith("known_positive")
                      ? "var(--status-good)"
                      : "var(--text-tertiary)";
              return (
                <button
                  key={p.id}
                  onClick={() => applyPreset(p)}
                  className="rounded-lg border p-3 text-left transition hover:brightness-110"
                  style={{
                    background: active ? "var(--surface-3)" : "var(--surface-1)",
                    borderColor: active ? "var(--div-down)" : "var(--hairline)",
                  }}
                >
                  <div className="flex items-start justify-between gap-2">
                    <span className="text-xs font-medium">{p.label}</span>
                    <span className="shrink-0 font-mono text-[10px]" style={{ color: kindColour }}>
                      {p.kind.replace(/_/g, " ")}
                    </span>
                  </div>
                  <p className="mt-1.5 text-[11px] leading-snug" style={{ color: "var(--text-secondary)" }}>
                    {p.why}
                  </p>
                </button>
              );
            })}
          </div>
        </section>

        {/* Case form + trace */}
        <div className="mb-6 grid gap-4 lg:grid-cols-[minmax(0,380px)_1fr]">
          <section
            className="rounded-lg border p-4 no-print"
            style={{ background: "var(--surface-1)", borderColor: "var(--hairline)" }}
          >
            <h2 className="mb-3 text-sm font-semibold">Case</h2>
            <div className="space-y-3">
              {(
                [
                  ["compound_name", "Compound name", "Ripasudil"],
                  ["smiles_or_id", "SMILES or ChEMBL ID", "CHEMBL3545284"],
                  ["target_disease", "Target disease", "idiopathic pulmonary fibrosis"],
                  ["cell_context", "Cell context", "A549"],
                  ["concentration", "Concentration", "1.0 uM"],
                ] as [keyof FormState, string, string][]
              ).map(([key, label, placeholder]) => (
                <div key={key}>
                  <label
                    htmlFor={key}
                    className="mb-1 block text-[10px] uppercase tracking-wider"
                    style={{ color: "var(--text-tertiary)" }}
                  >
                    {label}
                  </label>
                  <input
                    id={key}
                    value={form[key]}
                    onChange={(e) => setForm({ ...form, [key]: e.target.value })}
                    placeholder={placeholder}
                    spellCheck={false}
                    className="w-full rounded-md border px-2.5 py-2 text-xs outline-none focus:ring-1"
                    style={{
                      background: "var(--surface-2)",
                      borderColor: "var(--hairline)",
                      color: "var(--text-primary)",
                    }}
                  />
                </div>
              ))}

              {health?.disease_signatures_available?.length ? (
                <p className="text-[11px]" style={{ color: "var(--text-tertiary)" }}>
                  Curated reversal signatures available for: {health.disease_signatures_available.join(", ")}. Any
                  other disease runs pathway scoring only, and the cellular score is withheld rather than guessed.
                </p>
              ) : null}

              <div className="flex gap-2 pt-1">
                <button
                  onClick={run}
                  disabled={!canRun}
                  className="flex-1 rounded-md px-3 py-2 text-xs font-semibold transition disabled:opacity-40"
                  style={{ background: "var(--div-down)", color: "#ffffff" }}
                >
                  {running ? "Running…" : mode === "live" ? "Run live triage" : "Replay recorded run"}
                </button>
                {running && (
                  <button
                    onClick={stop}
                    className="rounded-md border px-3 py-2 text-xs"
                    style={{ borderColor: "var(--hairline)", color: "var(--text-secondary)" }}
                  >
                    Stop
                  </button>
                )}
              </div>

              {!health && (
                <p className="text-[11px]" style={{ color: "var(--status-warning)" }}>
                  Paste the Colab cloudflared URL above and connect first.
                </p>
              )}
              {runError && (
                <p className="text-[11px]" style={{ color: "var(--status-critical)" }}>
                  ✕ {runError}
                </p>
              )}
            </div>
          </section>

          <TracePanel events={events} running={running} />
        </div>

        <DossierView dossier={dossier} screen={screen} />

        <footer className="mt-8 border-t pt-4 text-[11px] hairline" style={{ color: "var(--text-tertiary)" }}>
          Research prototype for LSHC Innovate 2026. CellGemma predictions are unvalidated in-silico hypotheses, not
          evidence of efficacy, and nothing here is for clinical use. Model: google/cellgemma-e4b (Apache 2.0).
          Evidence: Europe PMC, ClinicalTrials.gov, Open Targets, ChEMBL.
        </footer>
      </div>
    </main>
  );
}

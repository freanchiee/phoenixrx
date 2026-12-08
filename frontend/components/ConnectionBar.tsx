"use client";

import type { Health, RunMode } from "@/lib/types";

interface Props {
  url: string;
  onUrlChange: (v: string) => void;
  onConnect: () => void;
  checking: boolean;
  health: Health | null;
  error: string | null;
  mode: RunMode;
  onModeChange: (m: RunMode) => void;
}

function StatusDot({ state }: { state: "ok" | "warn" | "down" | "idle" }) {
  const color =
    state === "ok"
      ? "var(--status-good)"
      : state === "warn"
        ? "var(--status-warning)"
        : state === "down"
          ? "var(--status-critical)"
          : "var(--text-tertiary)";
  return (
    <span
      aria-hidden
      className={`inline-block h-2.5 w-2.5 shrink-0 rounded-full ${state === "ok" ? "animate-pulseDot" : ""}`}
      style={{ background: color }}
    />
  );
}

export default function ConnectionBar({
  url,
  onUrlChange,
  onConnect,
  checking,
  health,
  error,
  mode,
  onModeChange,
}: Props) {
  const gpuOk = health?.gpu.available ?? false;
  const state: "ok" | "warn" | "down" | "idle" = error
    ? "down"
    : health
      ? gpuOk && health.agent.api_key_present
        ? "ok"
        : "warn"
      : checking
        ? "idle"
        : "idle";

  const label = error
    ? "Unreachable"
    : health
      ? gpuOk
        ? `Connected · ${health.gpu.name ?? "GPU"}`
        : "Connected · no GPU"
      : checking
        ? "Checking…"
        : "Not connected";

  return (
    <div
      className="sticky top-0 z-20 border-b backdrop-blur hairline no-print"
      style={{ background: "color-mix(in srgb, var(--surface-1) 88%, transparent)" }}
    >
      <div className="mx-auto flex max-w-[1600px] flex-col gap-3 px-6 py-3 lg:flex-row lg:items-center">
        <div className="flex items-center gap-3">
          <div
            className="flex h-8 w-8 items-center justify-center rounded-md text-sm font-bold"
            style={{ background: "var(--surface-3)", color: "var(--div-up)" }}
          >
            Rx
          </div>
          <div className="leading-tight">
            <div className="text-sm font-semibold tracking-tight">PhoenixRx</div>
            <div className="text-[11px]" style={{ color: "var(--text-tertiary)" }}>
              Agentic repurposing triage
            </div>
          </div>
        </div>

        <div className="flex flex-1 items-center gap-2">
          <label htmlFor="colab-url" className="sr-only">
            Colab backend URL
          </label>
          <input
            id="colab-url"
            value={url}
            onChange={(e) => onUrlChange(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter") onConnect();
            }}
            placeholder="https://your-tunnel.trycloudflare.com"
            spellCheck={false}
            className="min-w-0 flex-1 rounded-md border px-3 py-2 font-mono text-xs outline-none transition focus:ring-1"
            style={{
              background: "var(--surface-2)",
              borderColor: "var(--hairline)",
              color: "var(--text-primary)",
            }}
          />
          <button
            onClick={onConnect}
            disabled={checking || !url.trim()}
            className="rounded-md border px-3 py-2 text-xs font-medium transition disabled:opacity-40"
            style={{ background: "var(--surface-3)", borderColor: "var(--hairline)" }}
          >
            {checking ? "Checking…" : "Connect"}
          </button>
        </div>

        <div className="flex items-center gap-4">
          <div className="flex items-center gap-2 text-xs">
            <StatusDot state={state} />
            <span style={{ color: state === "down" ? "var(--status-critical)" : "var(--text-secondary)" }}>
              {label}
            </span>
          </div>

          <div
            className="flex items-center rounded-md border p-0.5 text-[11px]"
            style={{ borderColor: "var(--hairline)", background: "var(--surface-2)" }}
          >
            {(["live", "replay"] as RunMode[]).map((m) => (
              <button
                key={m}
                onClick={() => onModeChange(m)}
                className="rounded px-2.5 py-1 font-medium transition"
                style={
                  mode === m
                    ? { background: "var(--surface-3)", color: "var(--text-primary)" }
                    : { color: "var(--text-tertiary)" }
                }
              >
                {m === "live" ? "Live Colab GPU" : "Cached benchmark replay"}
              </button>
            ))}
          </div>
        </div>
      </div>

      {(error || (health && (!gpuOk || !health.agent.api_key_present))) && (
        <div className="mx-auto max-w-[1600px] px-6 pb-3">
          <div
            className="rounded-md border px-3 py-2 text-[11px]"
            style={{
              borderColor: error ? "var(--status-critical)" : "var(--status-warning)",
              color: "var(--text-secondary)",
              background: "var(--surface-2)",
            }}
          >
            {error ? (
              <>
                <strong style={{ color: "var(--status-critical)" }}>✕ Backend unreachable.</strong> {error} — check
                that the Colab notebook is still running and that the cloudflared URL is current.
              </>
            ) : (
              <>
                <strong style={{ color: "var(--status-warning)" }}>⚠ Partial readiness.</strong>{" "}
                {!gpuOk && "No CUDA device: CellGemma cannot run live. "}
                {!health?.agent.api_key_present && "ANTHROPIC_API_KEY is not set, so the evidence agent will not start."}
              </>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

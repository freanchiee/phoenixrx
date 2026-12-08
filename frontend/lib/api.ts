import type { Health, Preset, ScreenRequestBody, TraceEvent } from "./types";

export function normaliseBase(url: string): string {
  const trimmed = url.trim().replace(/\/+$/, "");
  if (!trimmed) return "";
  return /^https?:\/\//.test(trimmed) ? trimmed : `https://${trimmed}`;
}

export async function getHealth(base: string, signal?: AbortSignal): Promise<Health> {
  const r = await fetch(`${normaliseBase(base)}/health`, { signal, cache: "no-store" });
  if (!r.ok) throw new Error(`health check returned ${r.status}`);
  return (await r.json()) as Health;
}

export async function getPresets(base: string): Promise<Preset[]> {
  const r = await fetch(`${normaliseBase(base)}/api/presets`, { cache: "no-store" });
  if (!r.ok) throw new Error(`presets returned ${r.status}`);
  const data = (await r.json()) as { presets: Preset[] };
  return data.presets;
}

/**
 * Streams the full closed loop over SSE. EventSource cannot POST, so this reads
 * the response body directly and splits on the SSE record separator.
 */
export async function* streamPipeline(
  base: string,
  body: ScreenRequestBody,
  signal: AbortSignal,
): AsyncGenerator<TraceEvent> {
  const res = await fetch(`${normaliseBase(base)}/api/pipeline/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
    body: JSON.stringify(body),
    signal,
  });

  if (!res.ok || !res.body) {
    let detail = `backend returned ${res.status}`;
    try {
      const j = (await res.json()) as { detail?: string };
      if (j?.detail) detail = j.detail;
    } catch {
      /* body was not JSON */
    }
    yield { type: "error", message: detail };
    return;
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    let sep = buffer.indexOf("\n\n");
    while (sep !== -1) {
      const record = buffer.slice(0, sep);
      buffer = buffer.slice(sep + 2);
      for (const line of record.split("\n")) {
        if (!line.startsWith("data: ")) continue;
        try {
          yield JSON.parse(line.slice(6)) as TraceEvent;
        } catch {
          /* ignore a partial or malformed record */
        }
      }
      sep = buffer.indexOf("\n\n");
    }
  }
}

export function citationUrl(idType: string, id: string, url?: string): string {
  if (url) return url;
  const clean = id.replace(/^(PMID|PMCID|DOI|NCT|CHEMBL)\s*[:=]?\s*/i, "").trim();
  switch (idType.toUpperCase()) {
    case "PMID":
      return `https://pubmed.ncbi.nlm.nih.gov/${clean}/`;
    case "PMCID":
      return `https://europepmc.org/article/PMC/${clean}`;
    case "DOI":
      return `https://doi.org/${clean}`;
    case "NCT":
      return `https://clinicaltrials.gov/study/${clean}`;
    case "CHEMBL":
      return `https://www.ebi.ac.uk/chembl/compound_report_card/${clean}/`;
    default:
      return "#";
  }
}

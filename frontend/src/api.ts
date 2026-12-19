import type {
  ApiErrorInfo,
  BenchmarksPayload,
  CapabilitiesPayload,
  FinOpsCatalog,
  MetricsSummary,
  TicketExample,
  TokenCountPayload,
  TriageResponse
} from "./types";

export class ApiRequestError extends Error {
  public readonly info: ApiErrorInfo;

  constructor(info: ApiErrorInfo) {
    super(info.detail);
    this.name = "ApiRequestError";
    this.info = info;
  }
}

async function parseProblemError(resp: Response): Promise<ApiErrorInfo> {
  const retryHeader = resp.headers.get("Retry-After");
  const retryAfterSeconds = retryHeader ? Math.max(1, Number.parseInt(retryHeader, 10) || 5) : 0;
  try {
    const body = (await resp.json()) as { title?: string; detail?: string };
    return {
      status: resp.status,
      title: body.title ?? resp.statusText,
      detail: body.detail ?? "Erreur serveur inattendue.",
      retryAfterSeconds
    };
  } catch {
    return {
      status: resp.status,
      title: resp.statusText || "Erreur",
      detail: "Impossible de lire la réponse du serveur.",
      retryAfterSeconds
    };
  }
}

export async function fetchHealth(): Promise<{
  status: string;
  backend: string;
  model_version: string;
  public_fallback_active: boolean;
}> {
  const resp = await fetch("/healthz");
  if (!resp.ok) {
    throw new ApiRequestError(await parseProblemError(resp));
  }
  return resp.json();
}

export async function fetchCapabilities(): Promise<CapabilitiesPayload> {
  const resp = await fetch("/v1/capabilities");
  if (!resp.ok) {
    throw new ApiRequestError(await parseProblemError(resp));
  }
  return (await resp.json()) as CapabilitiesPayload;
}

export async function countTokens(text: string, signal?: AbortSignal): Promise<TokenCountPayload> {
  const resp = await fetch("/v1/tokens/count", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
    signal
  });
  if (!resp.ok) {
    throw new ApiRequestError(await parseProblemError(resp));
  }
  return (await resp.json()) as TokenCountPayload;
}

export async function fetchExamples(): Promise<TicketExample[]> {
  const resp = await fetch("/v1/examples");
  if (!resp.ok) {
    throw new ApiRequestError(await parseProblemError(resp));
  }
  const data = (await resp.json()) as { examples: TicketExample[] };
  return data.examples ?? [];
}

export async function fetchBenchmarks(): Promise<BenchmarksPayload> {
  const resp = await fetch("/v1/benchmarks");
  if (!resp.ok) {
    throw new ApiRequestError(await parseProblemError(resp));
  }
  return (await resp.json()) as BenchmarksPayload;
}

export async function fetchFinOpsCatalog(): Promise<FinOpsCatalog> {
  const resp = await fetch("/v1/finops/catalog");
  if (!resp.ok) {
    throw new ApiRequestError(await parseProblemError(resp));
  }
  return (await resp.json()) as FinOpsCatalog;
}

export async function fetchMetricsSummary(): Promise<MetricsSummary> {
  const resp = await fetch("/v1/metrics/summary");
  if (!resp.ok) {
    throw new ApiRequestError(await parseProblemError(resp));
  }
  return (await resp.json()) as MetricsSummary;
}

export async function submitTriage(params: {
  text: string;
  channel: string;
  bypassCache: boolean;
}): Promise<{ data: TriageResponse; rateLimitRemaining: string | null; rateLimitLimit: string | null }> {
  const resp = await fetch("/v1/triage", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      text: params.text,
      channel: params.channel,
      execution_mode: "standard",
      include_scores: true,
      bypass_cache: params.bypassCache
    })
  });
  if (!resp.ok) {
    throw new ApiRequestError(await parseProblemError(resp));
  }
  return {
    data: (await resp.json()) as TriageResponse,
    rateLimitRemaining: resp.headers.get("X-RateLimit-Remaining"),
    rateLimitLimit: resp.headers.get("X-RateLimit-Limit")
  };
}

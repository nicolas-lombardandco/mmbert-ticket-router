export type TeamId =
  | "facturation"
  | "support_technique"
  | "securite_rgpd"
  | "commercial"
  | "litige_juridique"
  | "autre";

export type Priority = "P1" | "P2" | "P3" | "P4";
export type RoutingStatus = "AUTO_ROUTE" | "HUMAN_TRIAGE" | "PRIORITY_ESCALATION";
export type DecisionStage =
  | "STAGE_1_DETERMINISTIC"
  | "STAGE_2_MMBERT_NEURAL"
  | "STAGE_2_STUB_DEV"
  | "STAGE_1_FALLBACK";

export interface TeamProbability {
  team: TeamId;
  probability: number;
}

export interface CriticalFlag {
  active: boolean;
  probability: number;
}

export interface LatencyBreakdown {
  stage1_ms: number;
  queue_wait_ms: number;
  stage2_ms: number;
  stage3_ms: number;
  total_ms: number;
  cache_hit: boolean;
}

export interface TriageResponse {
  request_id: string;
  model_version: string;
  policy_version: string;
  inference_backend?: string | null;
  status: RoutingStatus;
  degraded_mode: boolean;
  stage: DecisionStage;
  primary_team: TeamId;
  team_ranking: TeamProbability[];
  top_margin: number;
  priority: Priority;
  priority_score: number;
  churn_risk: CriticalFlag;
  legal_escalation: CriticalFlag;
  hostility_abuse: CriticalFlag;
  language: string;
  language_confidence: number;
  triggered_rules: string[];
  pii_types_detected: string[];
  decision_reasons: string[];
  input_truncated: boolean;
  input_tokens?: number;
  effective_tokens?: number;
  max_input_tokens?: number;
  hygiene_applied?: string[];
  team_needs_confirmation?: boolean;
  latency: LatencyBreakdown;
  fallback_note: string | null;
}

export interface CapabilitiesPayload {
  model_version: string;
  policy_version: string;
  inference_backend: string;
  max_input_tokens: number;
  over_limit_policy: string;
  truncation_head_ratio: number;
  max_payload_bytes: number;
  max_text_chars: number;
  supported_languages: string[];
  supported_teams: string[];
  hygiene_enabled: boolean;
}

export interface TokenCountPayload {
  raw_tokens: number;
  effective_tokens: number;
  max_input_tokens: number;
  exceeds_limit: boolean;
  hygiene_applied: string[];
}

export interface TicketExample {
  id: string;
  title: string;
  category: string;
  description: string;
  channel: string;
  text: string;
}

export interface TokenBucketLatency {
  bucket: string;
  count: number;
  p50_ms: number | null;
  p95_ms: number | null;
}

export interface RuntimeHealth {
  cpu_model: string | null;
  cpu_threads: number;
  max_concurrent_inferences: number;
  max_queue_depth: number;
  circuit_breaker_state: string;
  rss_mb: number | null;
  vm_hwm_mb: number | null;
  mem_limit_mb: number | null;
  uptime_seconds: number;
}

export interface LlmProviderPricing {
  id: string;
  provider: string;
  model: string;
  tier: string;
  input_usd_per_1m: number;
  cached_input_usd_per_1m?: number | null;
  output_usd_per_1m: number;
  eu_residency_uplift_pct?: number;
  supports_prompt_caching?: boolean;
  cached_input_discount?: number;
  source_url: string;
}

export interface FinOpsCatalog {
  schema_version?: string;
  pricing_updated_at: string;
  eur_per_usd: number;
  assumptions?: {
    safe_load_ratio: number;
    default_system_prompt_tokens: number;
    default_ticket_tokens: number;
    default_output_tokens: number;
    notes?: string;
  };
  default_safe_load_ratio?: number;
  default_system_prompt_tokens?: number;
  default_ticket_tokens?: number;
  default_output_tokens?: number;
  default_prompt_cache_discount?: number;
  self_hosted: {
    id?: string;
    label: string;
    monthly_cost_eur: number;
    marginal_cost_per_1m_eur: number;
    hosting_region: string;
  };
  llm_providers: LlmProviderPricing[];
}

export interface MetricsScope {
  total_requests: number;
  by_team: Record<string, number>;
  by_priority: Record<string, number>;
  by_status: Record<string, number>;
  by_stage: Record<string, number>;
  by_language: Record<string, number>;
  critical_flags: Record<string, number>;
  cache: Record<string, number>;
  cache_hit_rate?: number;
  hygiene_applied_rate?: number;
  http_limits: Record<string, number>;
  degraded_requests: number;
  latency_p50_ms: number | null;
  latency_p95_ms: number | null;
  latency_samples: number;
}

export interface MetricsSummary {
  healthy: boolean;
  retention_days?: number;
  all_time: MetricsScope;
  last_24h: MetricsScope;
  latency_by_token_bucket?: TokenBucketLatency[];
  runtime?: {
    backend_name: string;
    model_version: string;
    policy_version: string;
    queue_depth: number;
    max_queue_depth: number;
    circuit_state: string;
    cpu_threads: number;
    rate_limit_per_minute: number;
  };
  runtime_health?: RuntimeHealth;
}

export interface BenchmarkMetrics {
  overall_accuracy: number;
  team_accuracy: number;
  team_f1_macro: number;
  team_ece?: number;
  priority_accuracy: number;
  p1_recall: number;
  churn_risk_accuracy: number;
  churn_risk_f1?: number;
  churn_risk_recall?: number;
  legal_escalation_accuracy: number;
  legal_escalation_f1?: number;
  legal_escalation_recall: number;
  hostility_abuse_accuracy: number;
  hostility_abuse_f1?: number;
  hostility_abuse_recall?: number;
  language_accuracy: number;
}

export interface TrainingEpoch {
  epoch: number;
  train_loss: number;
  val_composite: number;
  overall_accuracy: number;
  team_accuracy: number;
  team_f1_macro: number;
  team_ece?: number;
  priority_accuracy: number;
  p1_recall: number;
  churn_risk_accuracy: number;
  churn_risk_f1?: number;
  churn_risk_recall?: number;
  legal_escalation_accuracy: number;
  legal_escalation_f1?: number;
  legal_escalation_recall: number;
  hostility_abuse_accuracy: number;
  hostility_abuse_f1?: number;
  hostility_abuse_recall?: number;
  language_accuracy: number;
}

export interface ActiveModelInfo {
  model_version?: string;
  base_model?: string;
  weights_sha256?: string;
  trained_at?: string;
  train_seconds?: number;
  train_examples?: number;
  val_examples?: number;
  test_examples?: number;
  temperatures?: Record<string, number>;
  arch_version?: string;
  pool_last_n_layers?: number;
  head_hidden_dim?: number | null;
  max_length?: number;
}

export interface BenchmarksPayload {
  model_version?: string;
  base_model?: string;
  architecture?: string;
  weights_sha256?: string;
  trained_at?: string;
  benchmark_matches_model?: boolean;
  active_model?: ActiveModelInfo;
  training_report?: {
    history: TrainingEpoch[];
    temperatures?: Record<string, number>;
    train_seconds?: number;
    val_ece_team_before?: number;
  };
  runtime_benchmarks?: {
    cpu_threads: number;
    allow_spinning: boolean;
    runtimes: Array<{
      runtime: string;
      status: string;
      samples?: number;
      disk_mb?: number;
      cold_start_s?: number;
      latency_p50_ms?: number;
      latency_p95_ms?: number;
      latency_p99_ms?: number;
      latency_mean_ms?: number;
      cpu_ms_per_req?: number;
      idle_cpu_pct?: number;
      rss_idle_mb?: number;
      rss_after_mb?: number;
      rss_peak_hwm_mb?: number;
      overall_accuracy?: number;
      team_f1_macro?: number;
      p1_recall?: number;
      legal_escalation_recall?: number;
      churn_risk_f1?: number;
      hostility_abuse_f1?: number;
      language_accuracy?: number;
      team_agreement_pct?: number;
      max_abs_logit_diff?: number;
      reference_runtime?: string;
      gate?: string;
      gate_reasons?: string[];
    }>;
  };
  per_team?: Record<
    string,
    { precision: number; recall: number; f1: number; support: number }
  >;
  dataset?: {
    total_unique_train: number;
    total_unique_val: number;
    total_unique_test: number;
    test_sha256: string;
    languages: Record<string, number>;
    leakage_count: number;
  };
  comparison?: {
    baseline_name?: string;
    tfidf_baseline?: BenchmarkMetrics;
    zero_shot?: BenchmarkMetrics;
    fine_tuned: BenchmarkMetrics;
    overall_gain_points: number;
  };
  calibration?: {
    temperatures: Record<string, number>;
    team_ece_before: number;
    team_ece_after: number;
  };
  hybrid_pipeline?: {
    stage1_short_circuit_rate: number;
    auto_route_rate: number;
    human_triage_rate: number;
    priority_escalation_rate: number;
    auto_route_team_accuracy: number;
    auto_route_count: number;
  };
  confusion_matrix?: {
    labels: TeamId[];
    matrix: number[][];
  };
  latency_benchmarks?: Array<{
    profile: string;
    p50_ms: number;
    p95_ms: number;
    mean_ms: number;
  }>;
  adversarial_examples?: Array<{
    id?: string;
    title: string;
    category?: string;
    baseline_team?: string;
    baseline_priority?: string;
    model_team?: string;
    model_team_prob?: number;
    model_priority?: string;
    model_churn_prob?: number;
    model_legal_prob?: number;
    model_hostility_prob?: number;
    before?: string;
    after?: string;
  }>;
  finops?: {
    dedicated_server_monthly_eur: number;
    marginal_cost_per_million_eur: number;
    reference_llm_cost_per_million_eur: number;
    note: string;
  };
}

export interface ApiErrorInfo {
  status: number;
  title: string;
  detail: string;
  retryAfterSeconds: number;
}

export const TEAM_LABELS: Record<TeamId, string> = {
  facturation: "Facturation",
  support_technique: "Support technique",
  securite_rgpd: "Sécurité & RGPD",
  commercial: "Commercial",
  litige_juridique: "Litige juridique",
  autre: "Autre"
};

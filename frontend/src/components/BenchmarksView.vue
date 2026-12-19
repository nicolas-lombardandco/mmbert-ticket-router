<script setup lang="ts">
import { computed, onMounted, ref } from "vue";
import { fetchBenchmarks, fetchFinOpsCatalog, fetchMetricsSummary } from "../api";
import FinOpsSimulator from "./FinOpsSimulator.vue";
import {
  TEAM_LABELS,
  type BenchmarksPayload,
  type FinOpsCatalog,
  type MetricsSummary,
  type TeamId,
  type TrainingEpoch
} from "../types";

const benchmarks = ref<BenchmarksPayload>({});
const metrics = ref<MetricsSummary | null>(null);
const finopsCatalog = ref<FinOpsCatalog | null>(null);
const metricsError = ref(false);
const loading = ref(false);

const CONTAINER_MEM_LIMIT_MB = 3072;

const history = computed<TrainingEpoch[]>(() => benchmarks.value.training_report?.history ?? []);

const bestEpoch = computed<TrainingEpoch | null>(() => {
  if (!history.value.length) return null;
  return history.value.reduce((best, cur) => (cur.val_composite > best.val_composite ? cur : best));
});

const seriesConfig = [
  { key: "overall_accuracy", label: "Val Acc globale", color: "#0f172a" },
  { key: "team_f1_macro", label: "Team F1 macro", color: "#2563eb" },
  { key: "churn_risk_f1", label: "Churn F1", color: "#d97706" },
  { key: "p1_recall", label: "P1 Recall", color: "#dc2626" },
  { key: "legal_escalation_recall", label: "Legal Recall", color: "#7c3aed" },
  { key: "val_composite", label: "Score composite", color: "#059669" }
] as const;

type SeriesKey = (typeof seriesConfig)[number]["key"];
const visibleSeries = ref<Record<SeriesKey, boolean>>({
  overall_accuracy: true,
  team_f1_macro: true,
  churn_risk_f1: true,
  p1_recall: true,
  legal_escalation_recall: true,
  val_composite: false
});

const SVG_W = 560;
const SVG_H = 220;
const PAD = { top: 18, right: 20, bottom: 32, left: 44 };
const PLOT_W = SVG_W - PAD.left - PAD.right;
const PLOT_H = SVG_H - PAD.top - PAD.bottom;

function xForIdx(idx: number, total: number): number {
  if (total <= 1) return PAD.left + PLOT_W / 2;
  return PAD.left + (idx / (total - 1)) * PLOT_W;
}

const lossBounds = computed(() => {
  const vals = history.value.map((e) => e.train_loss);
  if (!vals.length) return { min: 0, max: 1 };
  const max = Math.max(...vals);
  return { min: 0, max: Math.max(0.5, Math.ceil(max * 1.1 * 10) / 10) };
});

function yForLoss(val: number): number {
  const { min, max } = lossBounds.value;
  const ratio = (val - min) / Math.max(1e-6, max - min);
  return PAD.top + (1 - ratio) * PLOT_H;
}

const lossPolyline = computed(() =>
  history.value.map((e, i) => `${xForIdx(i, history.value.length).toFixed(1)},${yForLoss(e.train_loss).toFixed(1)}`).join(" ")
);

function yForUnit(val: number): number {
  return PAD.top + (1 - Math.max(0, Math.min(1, val))) * PLOT_H;
}

function metricPolyline(key: SeriesKey): string {
  return history.value
    .map((e, i) => {
      const raw = Number(e[key] ?? 0);
      return `${xForIdx(i, history.value.length).toFixed(1)},${yForUnit(raw).toFixed(1)}`;
    })
    .join(" ");
}

const lossDiagnosis = computed(() => {
  const h = history.value;
  if (h.length < 2) return null;
  const drops = h.slice(1).map((e, i) => e.train_loss - h[i].train_loss);
  const increases = drops.filter((d) => d > 0.01).length;
  const lastDrop = drops[drops.length - 1];
  const lastAccDelta = h[h.length - 1].overall_accuracy - h[h.length - 2].overall_accuracy;
  if (increases >= 2) {
    return {
      tone: "warn",
      label: "Oscillations détectées",
      text: `La loss remonte sur ${increases} transition(s) d'époque : envisager un LR plus bas ou un batch effectif plus grand.`
    };
  }
  if (lastDrop < -0.005 && lastAccDelta > 0.001) {
    return {
      tone: "ok",
      label: "Convergence saine (en cours)",
      text: "La loss et les métriques de validation progressent encore à la dernière époque — aucune trace de sur-apprentissage."
    };
  }
  return {
    tone: "info",
    label: "Plateau / convergence stable",
    text: "La loss se stabilise proprement ; le sélecteur best_state retient automatiquement le meilleur epoch sur validation."
  };
});

const baselineLabel = computed(
  () => benchmarks.value.comparison?.baseline_name ?? "TF-IDF + LogisticRegression"
);

const comparisonRows = computed(() => {
  const base = benchmarks.value.comparison?.tfidf_baseline ?? benchmarks.value.comparison?.zero_shot;
  const ft = benchmarks.value.comparison?.fine_tuned;
  if (!base || !ft) return [];
  const rows: Array<{ label: string; base: number; ft: number }> = [
    { label: "Exactitude globale (6 têtes)", base: base.overall_accuracy, ft: ft.overall_accuracy },
    { label: "F1 macro — team", base: base.team_f1_macro, ft: ft.team_f1_macro },
    { label: "Rappel — P1 (critique)", base: base.p1_recall, ft: ft.p1_recall },
    { label: "Rappel — legal_escalation", base: base.legal_escalation_recall, ft: ft.legal_escalation_recall },
    { label: "Exactitude — churn_risk", base: base.churn_risk_accuracy, ft: ft.churn_risk_accuracy },
    { label: "Exactitude — hostility_abuse", base: base.hostility_abuse_accuracy, ft: ft.hostility_abuse_accuracy },
    { label: "Exactitude — language", base: base.language_accuracy, ft: ft.language_accuracy }
  ];
  if (ft.churn_risk_f1 !== undefined && base.churn_risk_f1 !== undefined) {
    rows.splice(5, 0, { label: "F1 — churn_risk (positifs)", base: base.churn_risk_f1, ft: ft.churn_risk_f1 });
  }
  return rows;
});

const perTeamRows = computed(() => {
  const pt = benchmarks.value.per_team;
  if (!pt) return [];
  return (Object.keys(pt) as TeamId[]).map((team) => ({
    team,
    label: TEAM_LABELS[team] ?? team,
    ...pt[team]
  }));
});

const runtimeList = computed(() => benchmarks.value.runtime_benchmarks?.runtimes ?? []);

const maxRuntimeLatencyP95 = computed(() =>
  Math.max(1, ...runtimeList.value.map((x) => x.latency_p95_ms ?? 0))
);

const maxRuntimeRamMb = computed(() =>
  Math.max(CONTAINER_MEM_LIMIT_MB, ...runtimeList.value.map((x) => x.rss_peak_hwm_mb ?? 0))
);

const memLimitMarkerPct = computed(() =>
  Math.min(100, (CONTAINER_MEM_LIMIT_MB / maxRuntimeRamMb.value) * 100)
);

const runtimeSummary = computed(() => {
  const list = runtimeList.value;
  const winner = list.find((r) => r.gate === "RECOMMENDED");
  const refRt = list.find((r) => r.runtime === "pytorch_fp32") ?? list[0];
  if (!winner || !refRt) return null;

  const coldSpeedup =
    winner.cold_start_s && refRt.cold_start_s
      ? (refRt.cold_start_s / winner.cold_start_s).toFixed(1)
      : null;
  const p50DeltaPct =
    winner.latency_p50_ms && refRt.latency_p50_ms
      ? (((winner.latency_p50_ms - refRt.latency_p50_ms) / refRt.latency_p50_ms) * 100).toFixed(1)
      : null;
  const p95DeltaPct =
    winner.latency_p95_ms && refRt.latency_p95_ms
      ? (((winner.latency_p95_ms - refRt.latency_p95_ms) / refRt.latency_p95_ms) * 100).toFixed(1)
      : null;
  const ramPeakDeltaPct =
    winner.rss_peak_hwm_mb && refRt.rss_peak_hwm_mb
      ? (((winner.rss_peak_hwm_mb - refRt.rss_peak_hwm_mb) / refRt.rss_peak_hwm_mb) * 100).toFixed(1)
      : null;
  const diskDeltaPct =
    winner.disk_mb && refRt.disk_mb
      ? (((winner.disk_mb - refRt.disk_mb) / refRt.disk_mb) * 100).toFixed(1)
      : null;

  return {
    winnerName: winner.runtime,
    refName: refRt.runtime,
    coldSpeedup,
    p50DeltaPct,
    p95DeltaPct,
    ramPeakDeltaPct,
    diskDeltaPct,
    winnerPeakRamMb: winner.rss_peak_hwm_mb,
    refPeakRamMb: refRt.rss_peak_hwm_mb,
    winnerDiskMb: winner.disk_mb,
    winnerAgreementPct: winner.team_agreement_pct,
    winnerIdleCpuPct: winner.idle_cpu_pct
  };
});

const activeTemps = computed(() => {
  const t = benchmarks.value.active_model?.temperatures ?? benchmarks.value.calibration?.temperatures ?? {};
  return Object.entries(t);
});

const recommendedBenchP50 = computed(() => {
  const rts = benchmarks.value.runtime_benchmarks?.runtimes ?? [];
  const rec = rts.find((r) => r.gate === "RECOMMENDED") ?? rts.find((r) => r.status === "OK");
  return rec?.latency_p50_ms ?? null;
});

function formatUptime(sec: number | undefined): string {
  if (sec === undefined || Number.isNaN(sec)) return "—";
  if (sec < 60) return `${Math.round(sec)}s`;
  if (sec < 3600) return `${Math.floor(sec / 60)}m ${Math.round(sec % 60)}s`;
  const h = Math.floor(sec / 3600);
  const m = Math.floor((sec % 3600) / 60);
  return `${h}h ${m}m`;
}

function pct(val: number | undefined): string {
  if (val === undefined || Number.isNaN(val)) return "—";
  return `${(val * 100).toFixed(1)} %`;
}

function deltaPts(zs: number, ft: number): string {
  const d = (ft - zs) * 100;
  return `${d >= 0 ? "+" : ""}${d.toFixed(1)} pts`;
}

function cellOpacity(val: number, rowSum: number): string {
  if (rowSum <= 0 || val === 0) return "transparent";
  const ratio = Math.min(1, val / rowSum);
  return `rgba(15, 23, 42, ${Math.max(0.08, ratio * 0.85)})`;
}

function formatDate(iso: string | undefined): string {
  if (!iso) return "—";
  try {
    return new Date(iso).toLocaleString("fr-FR");
  } catch {
    return iso;
  }
}

async function loadAll() {
  loading.value = true;
  metricsError.value = false;
  try {
    benchmarks.value = await fetchBenchmarks();
  } catch {
    benchmarks.value = {};
  }
  try {
    metrics.value = await fetchMetricsSummary();
  } catch {
    metricsError.value = true;
  }
  try {
    finopsCatalog.value = await fetchFinOpsCatalog();
  } catch {
    finopsCatalog.value = null;
  } finally {
    loading.value = false;
  }
}

onMounted(() => {
  void loadAll();
});
</script>

<template>
  <div class="space-y-6">
    <!-- Active model & freshness banner -->
    <section
      v-if="benchmarks.active_model"
      class="bg-white border border-slate-200 rounded-xl p-4 flex flex-wrap items-center justify-between gap-3"
    >
      <div class="space-y-1 text-xs">
        <div class="flex flex-wrap items-center gap-2">
          <span class="font-semibold text-slate-900 text-sm">
            Modèle actif : <span class="font-mono">{{ benchmarks.active_model.model_version }}</span>
          </span>
          <span class="px-2 py-0.5 rounded font-mono bg-slate-100 text-slate-700 border border-slate-200">
            {{ benchmarks.active_model.arch_version }}
          </span>
          <span
            v-if="benchmarks.benchmark_matches_model === true"
            class="px-2 py-0.5 rounded font-medium bg-emerald-50 text-emerald-700 border border-emerald-200"
          >
            Benchmark à jour
          </span>
          <span
            v-else-if="benchmarks.benchmark_matches_model === false"
            class="px-2 py-0.5 rounded font-medium bg-amber-50 text-amber-800 border border-amber-300"
          >
            Benchmark obsolète (relancer ml.evaluate)
          </span>
        </div>
        <div class="text-slate-500 font-mono flex flex-wrap gap-x-3 gap-y-0.5">
          <span>train={{ benchmarks.active_model.train_examples }}</span>
          <span>val={{ benchmarks.active_model.val_examples }}</span>
          <span>test={{ benchmarks.active_model.test_examples }}</span>
          <span>durée={{ benchmarks.active_model.train_seconds?.toFixed(1) ?? "—" }}s</span>
          <span>entraîné={{ formatDate(benchmarks.active_model.trained_at) }}</span>
          <span v-if="benchmarks.active_model.weights_sha256">sha256={{ benchmarks.active_model.weights_sha256.slice(0, 12) }}…</span>
        </div>
      </div>
      <button
        type="button"
        class="px-3 py-1.5 rounded-lg border border-slate-300 bg-white hover:bg-slate-50 text-xs font-medium text-slate-700 disabled:opacity-50"
        :disabled="loading"
        @click="loadAll"
      >
        {{ loading ? "Actualisation…" : "Actualiser les données" }}
      </button>
    </section>

    <!-- Top KPI strip -->
    <section class="grid grid-cols-2 lg:grid-cols-4 gap-4">
      <div class="bg-white border border-slate-200 rounded-xl p-4">
        <div class="text-xs text-slate-500">Exactitude fine-tuné (test)</div>
        <div class="text-2xl font-semibold font-mono text-slate-900 mt-1 tabular-nums">
          {{ benchmarks.comparison ? pct(benchmarks.comparison.fine_tuned.overall_accuracy) : "—" }}
        </div>
        <div v-if="benchmarks.comparison" class="text-xs text-emerald-700 font-medium mt-0.5 tabular-nums">
          +{{ benchmarks.comparison.overall_gain_points }} pts vs TF-IDF
        </div>
      </div>
      <div class="bg-white border border-slate-200 rounded-xl p-4">
        <div class="text-xs text-slate-500">Meilleur score val (train report)</div>
        <div class="text-2xl font-semibold font-mono text-slate-900 mt-1 tabular-nums">
          {{ bestEpoch ? pct(bestEpoch.overall_accuracy) : "—" }}
        </div>
        <div v-if="bestEpoch" class="text-xs text-slate-500 mt-0.5 font-mono tabular-nums">
          Epoch {{ bestEpoch.epoch }}/{{ history.length }} · team F1 {{ pct(bestEpoch.team_f1_macro) }}
        </div>
      </div>
      <div class="bg-white border border-slate-200 rounded-xl p-4">
        <div class="text-xs text-slate-500">Requêtes servies (live)</div>
        <div class="text-2xl font-semibold font-mono text-slate-900 mt-1 tabular-nums">
          {{ metrics ? metrics.all_time.total_requests : "—" }}
        </div>
        <div class="text-xs text-slate-500 mt-0.5">
          {{ metricsError ? "Télémétrie temporairement indisponible" : "SQLite WAL · 0 PII" }}
        </div>
      </div>
      <div class="bg-white border border-slate-200 rounded-xl p-4">
        <div class="text-xs text-slate-500">Latence P50 / P95 (live)</div>
        <div class="text-2xl font-semibold font-mono text-slate-900 mt-1 tabular-nums">
          {{
            metrics && metrics.all_time.latency_p50_ms !== null
              ? `${metrics.all_time.latency_p50_ms.toFixed(0)} / ${metrics.all_time.latency_p95_ms?.toFixed(0)} ms`
              : "—"
          }}
        </div>
        <div class="text-xs text-slate-500 mt-0.5">Inférences hors cache</div>
      </div>
    </section>

    <!-- Training Curves (Loss + Validation Metrics) -->
    <section v-if="history.length" class="space-y-4">
      <div
        v-if="lossDiagnosis"
        class="rounded-lg border px-4 py-2.5 text-xs flex flex-wrap items-center justify-between gap-2"
        :class="
          lossDiagnosis.tone === 'ok'
            ? 'bg-emerald-50 border-emerald-200 text-emerald-900'
            : lossDiagnosis.tone === 'warn'
              ? 'bg-amber-50 border-amber-300 text-amber-900'
              : 'bg-slate-100 border-slate-200 text-slate-800'
        "
      >
        <span><strong>Diagnostic d'entraînement : {{ lossDiagnosis.label }}</strong> — {{ lossDiagnosis.text }}</span>
        <span v-if="bestEpoch" class="font-mono">loss min={{ history[history.length - 1].train_loss.toFixed(4) }} · best epoch={{ bestEpoch.epoch }}</span>
      </div>

      <div class="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <!-- Loss curve -->
        <div class="bg-white border border-slate-200 rounded-xl p-5">
          <div class="flex items-center justify-between mb-3">
            <h2 class="text-sm font-semibold text-slate-900">Courbe de Loss (entraînement)</h2>
            <span class="text-xs font-mono text-slate-500">{{ history.length }} époques</span>
          </div>
          <svg :viewBox="`0 0 ${SVG_W} ${SVG_H}`" class="w-full h-auto" role="img" aria-label="Courbe de loss par époque">
            <!-- Horizontal grid -->
            <g v-for="step in 4" :key="step">
              <line
                :x1="PAD.left"
                :x2="SVG_W - PAD.right"
                :y1="PAD.top + ((step - 1) / 3) * PLOT_H"
                :y2="PAD.top + ((step - 1) / 3) * PLOT_H"
                stroke="#e2e8f0"
                stroke-width="1"
              />
              <text
                :x="PAD.left - 8"
                :y="PAD.top + ((step - 1) / 3) * PLOT_H + 4"
                text-anchor="end"
                font-size="10"
                fill="#64748b"
                font-family="monospace"
              >
                {{ (lossBounds.max * (1 - (step - 1) / 3)).toFixed(1) }}
              </text>
            </g>
            <!-- Loss polyline -->
            <polyline :points="lossPolyline" fill="none" stroke="#dc2626" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round" />
            <!-- Data points & x labels -->
            <g v-for="(ep, i) in history" :key="ep.epoch">
              <circle
                :cx="xForIdx(i, history.length)"
                :cy="yForLoss(ep.train_loss)"
                r="4"
                fill="#dc2626"
                stroke="#ffffff"
                stroke-width="1.5"
              >
                <title>Epoch {{ ep.epoch }} : loss = {{ ep.train_loss.toFixed(4) }}</title>
              </circle>
              <text
                :x="xForIdx(i, history.length)"
                :y="yForLoss(ep.train_loss) - 9"
                text-anchor="middle"
                font-size="9"
                fill="#991b1b"
                font-family="monospace"
              >
                {{ ep.train_loss.toFixed(2) }}
              </text>
              <text
                :x="xForIdx(i, history.length)"
                :y="SVG_H - 10"
                text-anchor="middle"
                font-size="10"
                fill="#64748b"
                font-family="monospace"
              >
                E{{ ep.epoch }}
              </text>
            </g>
          </svg>
        </div>

        <!-- Validation metrics curves -->
        <div class="bg-white border border-slate-200 rounded-xl p-5">
          <div class="flex flex-wrap items-center justify-between gap-2 mb-2">
            <h2 class="text-sm font-semibold text-slate-900">Courbes de validation par époque</h2>
          </div>
          <div class="flex flex-wrap gap-1.5 mb-2">
            <button
              v-for="s in seriesConfig"
              :key="s.key"
              type="button"
              class="inline-flex items-center gap-1.5 px-2 py-0.5 rounded text-[11px] font-medium border transition-opacity"
              :class="visibleSeries[s.key] ? 'opacity-100 bg-white border-slate-300 text-slate-800' : 'opacity-40 bg-slate-50 border-slate-200 text-slate-500'"
              @click="visibleSeries[s.key] = !visibleSeries[s.key]"
            >
              <span class="w-2.5 h-2.5 rounded-full" :style="{ backgroundColor: s.color }" />
              <span>{{ s.label }}</span>
            </button>
          </div>
          <svg :viewBox="`0 0 ${SVG_W} ${SVG_H}`" class="w-full h-auto" role="img" aria-label="Courbes de validation par époque">
            <g v-for="step in 5" :key="step">
              <line
                :x1="PAD.left"
                :x2="SVG_W - PAD.right"
                :y1="PAD.top + ((step - 1) / 4) * PLOT_H"
                :y2="PAD.top + ((step - 1) / 4) * PLOT_H"
                stroke="#e2e8f0"
                stroke-width="1"
              />
              <text
                :x="PAD.left - 8"
                :y="PAD.top + ((step - 1) / 4) * PLOT_H + 4"
                text-anchor="end"
                font-size="10"
                fill="#64748b"
                font-family="monospace"
              >
                {{ (100 - (step - 1) * 25) }}%
              </text>
            </g>
            <!-- Best epoch marker -->
            <line
              v-if="bestEpoch"
              :x1="xForIdx(bestEpoch.epoch - 1, history.length)"
              :x2="xForIdx(bestEpoch.epoch - 1, history.length)"
              :y1="PAD.top"
              :y2="SVG_H - PAD.bottom"
              stroke="#059669"
              stroke-dasharray="4 3"
              stroke-width="1.2"
            />
            <g v-for="s in seriesConfig" :key="s.key">
              <polyline
                v-if="visibleSeries[s.key]"
                :points="metricPolyline(s.key)"
                fill="none"
                :stroke="s.color"
                stroke-width="2"
                stroke-linejoin="round"
              />
              <circle
                v-for="(ep, i) in visibleSeries[s.key] ? history : []"
                :key="`${s.key}-${ep.epoch}`"
                :cx="xForIdx(i, history.length)"
                :cy="yForUnit(Number(ep[s.key] ?? 0))"
                r="3"
                :fill="s.color"
              >
                <title>E{{ ep.epoch }} · {{ s.label }} = {{ pct(Number(ep[s.key] ?? 0)) }}</title>
              </circle>
            </g>
            <text
              v-for="(ep, i) in history"
              :key="`x-${ep.epoch}`"
              :x="xForIdx(i, history.length)"
              :y="SVG_H - 10"
              text-anchor="middle"
              font-size="10"
              fill="#64748b"
              font-family="monospace"
            >
              E{{ ep.epoch }}
            </text>
          </svg>
        </div>
      </div>

      <!-- Epoch-by-epoch history table -->
      <div class="bg-white border border-slate-200 rounded-xl p-5">
        <div class="flex flex-wrap items-center justify-between gap-2 mb-3">
          <h2 class="text-sm font-semibold text-slate-900">Historique détaillé par époque (validation)</h2>
          <div class="flex flex-wrap gap-2 text-[11px] font-mono text-slate-500">
            <span v-for="[head, temp] in activeTemps" :key="head" class="bg-slate-50 border border-slate-200 px-2 py-0.5 rounded">
              T({{ head }})={{ temp }}
            </span>
          </div>
        </div>
        <div class="overflow-x-auto">
          <table class="w-full text-xs">
            <thead>
              <tr class="border-b border-slate-200 text-slate-500 text-right">
                <th class="py-2 pr-2 text-left font-medium">Époque</th>
                <th class="py-2 px-2 font-medium">Loss</th>
                <th class="py-2 px-2 font-medium">Composite</th>
                <th class="py-2 px-2 font-medium">Val Acc</th>
                <th class="py-2 px-2 font-medium">Team F1</th>
                <th class="py-2 px-2 font-medium">ECE</th>
                <th class="py-2 px-2 font-medium">Churn F1</th>
                <th class="py-2 px-2 font-medium">Legal Rec</th>
                <th class="py-2 px-2 font-medium">P1 Rec</th>
                <th class="py-2 pl-2 font-medium">Lang Acc</th>
              </tr>
            </thead>
            <tbody>
              <tr
                v-for="ep in history"
                :key="ep.epoch"
                class="border-b border-slate-100 last:border-0 text-right font-mono tabular-nums"
                :class="bestEpoch && ep.epoch === bestEpoch.epoch ? 'bg-emerald-50/70 font-semibold text-slate-900' : 'text-slate-700'"
              >
                <td class="py-2 pr-2 text-left">
                  E{{ ep.epoch }}
                  <span v-if="bestEpoch && ep.epoch === bestEpoch.epoch" class="ml-1 text-[10px] font-sans font-semibold text-emerald-700">best</span>
                </td>
                <td class="py-2 px-2">{{ ep.train_loss.toFixed(4) }}</td>
                <td class="py-2 px-2">{{ ep.val_composite.toFixed(4) }}</td>
                <td class="py-2 px-2">{{ pct(ep.overall_accuracy) }}</td>
                <td class="py-2 px-2">{{ pct(ep.team_f1_macro) }}</td>
                <td class="py-2 px-2">{{ ep.team_ece !== undefined ? ep.team_ece.toFixed(3) : "—" }}</td>
                <td class="py-2 px-2">{{ pct(ep.churn_risk_f1) }}</td>
                <td class="py-2 px-2">{{ pct(ep.legal_escalation_recall) }}</td>
                <td class="py-2 px-2">{{ pct(ep.p1_recall) }}</td>
                <td class="py-2 pl-2">{{ pct(ep.language_accuracy) }}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </section>

    <!-- Baseline vs Fine-tuned table -->
    <section class="bg-white border border-slate-200 rounded-xl p-5">
      <div class="flex flex-wrap items-center justify-between gap-2 mb-4">
        <h2 class="text-sm font-semibold text-slate-900">
          Comparatif {{ baselineLabel }} vs Fine-Tuné (lot de test gelé)
        </h2>
        <span v-if="benchmarks.dataset" class="text-xs font-mono text-slate-500">
          train={{ benchmarks.dataset.total_unique_train }} · val={{ benchmarks.dataset.total_unique_val }} · test={{ benchmarks.dataset.total_unique_test }} · fuites={{ benchmarks.dataset.leakage_count }}
        </span>
      </div>
      <div class="overflow-x-auto">
        <table class="w-full text-sm">
          <thead>
            <tr class="border-b border-slate-200 text-xs text-slate-500 text-left">
              <th class="py-2 pr-4 font-medium">Dimension</th>
              <th class="py-2 px-3 font-medium text-right">{{ baselineLabel }}</th>
              <th class="py-2 px-3 font-medium text-right">mmBERT-base</th>
              <th class="py-2 pl-3 font-medium text-right">Gain</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="row in comparisonRows" :key="row.label" class="border-b border-slate-100 last:border-0">
              <td class="py-2.5 pr-4 text-slate-800">{{ row.label }}</td>
              <td class="py-2.5 px-3 text-right font-mono text-slate-500 tabular-nums">{{ pct(row.base) }}</td>
              <td class="py-2.5 px-3 text-right font-mono font-semibold text-slate-900 tabular-nums">{{ pct(row.ft) }}</td>
              <td class="py-2.5 pl-3 text-right font-mono text-emerald-700 font-medium tabular-nums">{{ deltaPts(row.base, row.ft) }}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>

    <!-- Confusion matrix + Per-team breakdown -->
    <div class="grid grid-cols-1 lg:grid-cols-12 gap-6">
      <section v-if="benchmarks.confusion_matrix" class="lg:col-span-7 bg-white border border-slate-200 rounded-xl p-5">
        <h2 class="text-sm font-semibold text-slate-900 mb-3">Matrice de confusion — Routage d'équipe</h2>
        <div class="overflow-x-auto">
          <table class="w-full text-xs border-collapse">
            <thead>
              <tr>
                <th class="p-1.5 text-left text-slate-500 font-medium">Réel \ Préd.</th>
                <th v-for="lbl in benchmarks.confusion_matrix.labels" :key="lbl" class="p-1.5 text-center font-medium text-slate-600">
                  {{ TEAM_LABELS[lbl].split(" ")[0] }}
                </th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="(row, rIdx) in benchmarks.confusion_matrix.matrix" :key="rIdx">
                <td class="p-1.5 font-medium text-slate-700 whitespace-nowrap">
                  {{ TEAM_LABELS[benchmarks.confusion_matrix.labels[rIdx]] }}
                </td>
                <td
                  v-for="(val, cIdx) in row"
                  :key="cIdx"
                  class="p-2 text-center font-mono tabular-nums border border-slate-100 rounded-sm"
                  :style="{
                    backgroundColor: cellOpacity(val, row.reduce((a, b) => a + b, 0)),
                    color: val / Math.max(1, row.reduce((a, b) => a + b, 0)) > 0.45 ? '#fff' : '#0f172a'
                  }"
                >
                  {{ val }}
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>

      <section class="lg:col-span-5 bg-white border border-slate-200 rounded-xl p-5 space-y-4">
        <h2 class="text-sm font-semibold text-slate-900">Latence GPU vs CPU</h2>
        <div class="space-y-2.5">
          <div
            v-for="b in benchmarks.latency_benchmarks ?? []"
            :key="b.profile"
            class="rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 flex items-center justify-between text-xs"
          >
            <span class="font-medium text-slate-800">{{ b.profile }}</span>
            <span class="font-mono text-slate-700 tabular-nums">P50 {{ b.p50_ms }} · P95 {{ b.p95_ms }} ms</span>
          </div>
        </div>
        <div v-if="perTeamRows.length" class="pt-2 border-t border-slate-100">
          <h3 class="text-xs font-semibold text-slate-700 mb-2">Détail par équipe (test)</h3>
          <table class="w-full text-[11px] font-mono tabular-nums">
            <thead>
              <tr class="text-slate-500 text-right border-b border-slate-200">
                <th class="py-1 text-left font-sans font-medium">Équipe</th>
                <th class="py-1 px-1">P</th>
                <th class="py-1 px-1">R</th>
                <th class="py-1 px-1">F1</th>
                <th class="py-1 pl-1">N</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="t in perTeamRows" :key="t.team" class="border-b border-slate-50 text-right">
                <td class="py-1 text-left font-sans text-slate-700">{{ t.label }}</td>
                <td class="py-1 px-1">{{ pct(t.precision) }}</td>
                <td class="py-1 px-1">{{ pct(t.recall) }}</td>
                <td class="py-1 px-1 font-semibold">{{ pct(t.f1) }}</td>
                <td class="py-1 pl-1 text-slate-500">{{ t.support }}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>
    </div>

    <!-- Runtime Comparison (PyTorch FP32 vs ONNX FP32 / FP16 / INT8 dynamic) -->
    <section v-if="runtimeList.length" class="bg-white border border-slate-200 rounded-xl p-5 space-y-5">
      <div class="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 class="text-sm font-semibold text-slate-900">
            Benchmark Runtimes CPU (PyTorch FP32 vs ONNX FP32 / FP16 / INT8)
          </h2>
          <p class="text-xs text-slate-500 mt-0.5">
            Exécution en sous-processus isolés sur le lot de test gelé ({{ runtimeList[0]?.samples ?? "—" }} tickets) ·
            {{ runtimeList.length }} runtimes évalués (têtes MLP &amp; LayerNorm protégées en FP32, zéro PyTorch en prod)
          </p>
        </div>
        <span class="text-xs font-mono text-slate-500">
          threads={{ benchmarks.runtime_benchmarks?.cpu_threads }} · allow_spinning={{ benchmarks.runtime_benchmarks?.allow_spinning ? 1 : 0 }}
        </span>
      </div>

      <!-- Winner highlight strip -->
      <div
        v-if="runtimeSummary"
        class="grid grid-cols-2 lg:grid-cols-4 gap-3 rounded-lg border border-emerald-200 bg-emerald-50/60 p-3.5 text-xs"
      >
        <div>
          <div class="text-emerald-800 font-medium">Runtime retenu</div>
          <div class="font-mono font-semibold text-emerald-950 text-sm mt-0.5">{{ runtimeSummary.winnerName }}</div>
          <div class="text-[11px] text-emerald-700 mt-0.5">
            Accord {{ runtimeSummary.winnerAgreementPct?.toFixed(1) ?? "—" }} % · repos {{ runtimeSummary.winnerIdleCpuPct?.toFixed(2) ?? "—" }} %
          </div>
        </div>
        <div>
          <div class="text-emerald-800 font-medium">Pic RAM VmHWM</div>
          <div class="font-mono font-semibold text-emerald-950 text-sm mt-0.5 tabular-nums">
            {{ runtimeSummary.winnerPeakRamMb?.toFixed(0) ?? "—" }} Mo
          </div>
          <div v-if="runtimeSummary.ramPeakDeltaPct" class="text-[11px] text-emerald-700 mt-0.5 font-mono tabular-nums">
            {{ runtimeSummary.ramPeakDeltaPct }} % vs {{ runtimeSummary.refName }} (plafond 3 Go)
          </div>
        </div>
        <div>
          <div class="text-emerald-800 font-medium">Latence P50 / P95</div>
          <div class="font-mono font-semibold text-emerald-950 text-sm mt-0.5 tabular-nums">
            {{ runtimeSummary.p50DeltaPct ?? "—" }} % / {{ runtimeSummary.p95DeltaPct ?? "—" }} %
          </div>
          <div v-if="runtimeSummary.coldSpeedup" class="text-[11px] text-emerald-700 mt-0.5 font-mono tabular-nums">
            Cold start {{ runtimeSummary.coldSpeedup }}× plus rapide
          </div>
        </div>
        <div>
          <div class="text-emerald-800 font-medium">Empreinte disque</div>
          <div class="font-mono font-semibold text-emerald-950 text-sm mt-0.5 tabular-nums">
            {{ runtimeSummary.winnerDiskMb?.toFixed(0) ?? "—" }} Mo
          </div>
          <div v-if="runtimeSummary.diskDeltaPct" class="text-[11px] text-emerald-700 mt-0.5 font-mono tabular-nums">
            {{ runtimeSummary.diskDeltaPct }} % vs {{ runtimeSummary.refName }}
          </div>
        </div>
      </div>

      <!-- Visual bars: Latency P50/P95 & Peak RAM with 3 GB ceiling marker -->
      <div class="grid grid-cols-1 md:grid-cols-2 gap-4">
        <div class="rounded-lg border border-slate-200 bg-slate-50/60 p-3.5 space-y-2.5">
          <div class="text-xs font-semibold text-slate-700">Latence P50 / P95 (ms — plus bas = mieux)</div>
          <div v-for="rt in runtimeList" :key="`lat-${rt.runtime}`" class="space-y-1 text-[11px] font-mono">
            <div class="flex items-center justify-between text-slate-700">
              <span :class="rt.gate === 'RECOMMENDED' ? 'font-semibold text-emerald-900' : ''">{{ rt.runtime }}</span>
              <span class="tabular-nums">{{ rt.latency_p50_ms?.toFixed(1) ?? "—" }} / {{ rt.latency_p95_ms?.toFixed(1) ?? "—" }} ms</span>
            </div>
            <div class="h-2.5 bg-slate-200 rounded-full overflow-hidden flex">
              <div
                class="h-full rounded-full transition-all"
                :class="rt.gate === 'RECOMMENDED' ? 'bg-emerald-600' : rt.gate === 'REJECTED' ? 'bg-rose-500' : 'bg-slate-600'"
                :style="{ width: `${Math.min(100, ((rt.latency_p95_ms ?? 0) / maxRuntimeLatencyP95) * 100)}%` }"
              />
            </div>
          </div>
        </div>

        <div class="rounded-lg border border-slate-200 bg-slate-50/60 p-3.5 space-y-2.5">
          <div class="flex items-center justify-between text-xs">
            <span class="font-semibold text-slate-700">RAM pic VmHWM (Mo — plus bas = mieux)</span>
            <span class="text-[10px] font-mono text-amber-700">Plafond conteneur : 3 072 Mo</span>
          </div>
          <div v-for="rt in runtimeList" :key="`ram-${rt.runtime}`" class="space-y-1 text-[11px] font-mono">
            <div class="flex items-center justify-between text-slate-700">
              <span :class="rt.gate === 'RECOMMENDED' ? 'font-semibold text-emerald-900' : ''">{{ rt.runtime }}</span>
              <span
                class="tabular-nums"
                :class="(rt.rss_peak_hwm_mb ?? 0) > CONTAINER_MEM_LIMIT_MB ? 'text-rose-700 font-semibold' : ''"
              >
                {{ rt.rss_peak_hwm_mb?.toFixed(0) ?? "—" }} Mo
                <span class="text-slate-400 font-normal">(disque {{ rt.disk_mb?.toFixed(0) ?? "—" }} Mo)</span>
              </span>
            </div>
            <div class="relative h-2.5 bg-slate-200 rounded-full overflow-hidden flex">
              <div
                class="h-full rounded-full transition-all"
                :class="
                  (rt.rss_peak_hwm_mb ?? 0) > CONTAINER_MEM_LIMIT_MB
                    ? 'bg-amber-600'
                    : rt.gate === 'RECOMMENDED'
                      ? 'bg-emerald-600'
                      : rt.gate === 'REJECTED'
                        ? 'bg-rose-500'
                        : 'bg-slate-600'
                "
                :style="{ width: `${Math.min(100, ((rt.rss_peak_hwm_mb ?? 0) / maxRuntimeRamMb) * 100)}%` }"
              />
              <div
                class="absolute top-0 bottom-0 w-0.5 bg-amber-700/80"
                :style="{ left: `${memLimitMarkerPct}%` }"
                title="Limite mémoire conteneur : 3 072 Mo (sans swap)"
              />
            </div>
          </div>
        </div>
      </div>

      <!-- Detailed comparison table -->
      <div class="overflow-x-auto">
        <table class="w-full text-xs font-mono tabular-nums">
          <thead>
            <tr class="border-b border-slate-200 text-slate-500 text-right font-sans">
              <th class="py-2 pr-2 text-left font-medium">Runtime</th>
              <th class="py-2 px-1.5 font-medium">Disque</th>
              <th class="py-2 px-1.5 font-medium">Cold</th>
              <th class="py-2 px-1.5 font-medium">P50 / P95</th>
              <th class="py-2 px-1.5 font-medium">CPU/req</th>
              <th class="py-2 px-1.5 font-medium">Repos</th>
              <th class="py-2 px-1.5 font-medium">RSS / Pic</th>
              <th class="py-2 px-1.5 font-medium">Acc</th>
              <th class="py-2 px-1.5 font-medium">Team F1</th>
              <th class="py-2 px-1.5 font-medium">Churn F1</th>
              <th class="py-2 px-1.5 font-medium">Host F1</th>
              <th class="py-2 px-1.5 font-medium">P1 / Legal</th>
              <th class="py-2 px-1.5 font-medium">Accord</th>
              <th class="py-2 pl-2 font-medium text-center">Gate</th>
            </tr>
          </thead>
          <tbody>
            <template v-for="rt in runtimeList" :key="rt.runtime">
              <tr
                class="border-b border-slate-100 last:border-0 text-right"
                :class="
                  rt.gate === 'RECOMMENDED'
                    ? 'bg-emerald-50/70 font-semibold text-slate-900'
                    : rt.gate === 'REJECTED'
                      ? 'bg-rose-50/40 text-slate-700'
                      : 'text-slate-700'
                "
              >
                <td class="py-2 pr-2 text-left whitespace-nowrap">
                  {{ rt.runtime }}
                  <span v-if="rt.max_abs_logit_diff !== undefined && rt.max_abs_logit_diff > 0" class="block text-[10px] text-slate-400 font-normal">
                    Δlogit={{ rt.max_abs_logit_diff.toFixed(5) }}
                  </span>
                </td>
                <td class="py-2 px-1.5 whitespace-nowrap">{{ rt.disk_mb?.toFixed(0) ?? "—" }} Mo</td>
                <td class="py-2 px-1.5 whitespace-nowrap">{{ rt.cold_start_s?.toFixed(2) ?? "—" }}s</td>
                <td class="py-2 px-1.5 whitespace-nowrap">{{ rt.latency_p50_ms?.toFixed(1) ?? "—" }} / {{ rt.latency_p95_ms?.toFixed(1) ?? "—" }}</td>
                <td class="py-2 px-1.5 whitespace-nowrap">{{ rt.cpu_ms_per_req?.toFixed(0) ?? "—" }}ms</td>
                <td class="py-2 px-1.5 whitespace-nowrap">{{ rt.idle_cpu_pct?.toFixed(2) ?? "—" }}%</td>
                <td
                  class="py-2 px-1.5 whitespace-nowrap"
                  :class="(rt.rss_peak_hwm_mb ?? 0) > CONTAINER_MEM_LIMIT_MB ? 'text-amber-800 font-semibold' : ''"
                >
                  {{ rt.rss_after_mb?.toFixed(0) ?? "—" }} / {{ rt.rss_peak_hwm_mb?.toFixed(0) ?? "—" }}
                </td>
                <td class="py-2 px-1.5">{{ pct(rt.overall_accuracy) }}</td>
                <td class="py-2 px-1.5">{{ pct(rt.team_f1_macro) }}</td>
                <td class="py-2 px-1.5" :class="rt.gate === 'REJECTED' && (rt.churn_risk_f1 ?? 1) < 0.85 ? 'text-rose-700 font-semibold' : ''">
                  {{ pct(rt.churn_risk_f1) }}
                </td>
                <td class="py-2 px-1.5">{{ pct(rt.hostility_abuse_f1) }}</td>
                <td class="py-2 px-1.5 whitespace-nowrap">{{ pct(rt.p1_recall) }} / {{ pct(rt.legal_escalation_recall) }}</td>
                <td class="py-2 px-1.5">{{ rt.team_agreement_pct?.toFixed(1) ?? "—" }}%</td>
                <td class="py-2 pl-2 text-center font-sans">
                  <span
                    class="px-2 py-0.5 rounded text-[10px] font-semibold border whitespace-nowrap"
                    :class="
                      rt.gate === 'REJECTED'
                        ? 'bg-red-50 text-red-700 border-red-200'
                        : rt.gate === 'RECOMMENDED'
                          ? 'bg-emerald-600 text-white border-emerald-700'
                          : 'bg-slate-100 text-slate-700 border-slate-200'
                    "
                  >
                    {{ rt.gate === "RECOMMENDED" ? "RETENU" : rt.gate }}
                  </span>
                </td>
              </tr>
              <tr v-if="rt.gate_reasons?.length" class="border-b border-slate-100 bg-rose-50/30">
                <td colspan="14" class="py-1.5 px-2 text-[11px] font-sans text-rose-800">
                  <strong>Motifs de rejet ({{ rt.runtime }}) :</strong> {{ rt.gate_reasons.join(" · ") }}
                </td>
              </tr>
            </template>
          </tbody>
        </table>
      </div>
    </section>

    <!-- Live runtime health & latency by token bucket (MLOps / SRE) -->
    <section v-if="metrics?.runtime_health || metrics?.latency_by_token_bucket?.length" class="bg-white border border-slate-200 rounded-xl p-5 space-y-4">
      <div class="flex flex-wrap items-center justify-between gap-2">
        <h2 class="text-sm font-semibold text-slate-900">Santé runtime live &amp; Latence par tranche de tokens</h2>
        <span v-if="metrics?.runtime_health" class="text-xs font-mono text-slate-500">
          Circuit: <strong :class="metrics.runtime_health.circuit_breaker_state === 'CLOSED' ? 'text-emerald-700' : 'text-red-700'">{{ metrics.runtime_health.circuit_breaker_state }}</strong>
          · Uptime {{ formatUptime(metrics.runtime_health.uptime_seconds) }}
        </span>
      </div>
      <div v-if="metrics?.runtime_health" class="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs">
        <div class="rounded-lg border border-slate-200 bg-slate-50 p-3">
          <div class="text-slate-500">Processeur hôte</div>
          <div class="font-mono font-semibold text-slate-900 mt-0.5 truncate" :title="metrics.runtime_health.cpu_model ?? ''">
            {{ metrics.runtime_health.cpu_model ?? "CPU générique" }}
          </div>
          <div class="text-[10px] text-slate-500 mt-0.5 font-mono">
            {{ metrics.runtime_health.cpu_threads }} threads · {{ metrics.runtime_health.max_concurrent_inferences }} actif + file {{ metrics.runtime_health.max_queue_depth }}
          </div>
        </div>
        <div class="rounded-lg border border-slate-200 bg-slate-50 p-3">
          <div class="text-slate-500">Mémoire conteneur (RSS / Pic VmHWM)</div>
          <div class="font-mono font-semibold text-slate-900 mt-0.5 tabular-nums">
            {{ metrics.runtime_health.rss_mb !== null ? `${metrics.runtime_health.rss_mb.toFixed(0)} Mo` : "—" }}
            /
            {{ metrics.runtime_health.vm_hwm_mb !== null ? `${metrics.runtime_health.vm_hwm_mb.toFixed(0)} Mo` : "—" }}
          </div>
          <div class="text-[10px] text-slate-500 mt-0.5 font-mono">
            Plafond : {{ metrics.runtime_health.mem_limit_mb !== null ? `${metrics.runtime_health.mem_limit_mb.toFixed(0)} Mo` : "non borné" }}
          </div>
        </div>
        <div class="rounded-lg border border-slate-200 bg-slate-50 p-3">
          <div class="text-slate-500">Efficacité pipeline (live)</div>
          <div class="font-mono font-semibold text-slate-900 mt-0.5 tabular-nums">
            Cache {{ ((metrics.all_time.cache_hit_rate ?? 0) * 100).toFixed(1) }} % · Hygiène {{ ((metrics.all_time.hygiene_applied_rate ?? 0) * 100).toFixed(1) }} %
          </div>
          <div class="text-[10px] text-slate-500 mt-0.5 font-mono">
            SQLite WAL · 0 PII stockée
          </div>
        </div>
      </div>

      <div v-if="metrics?.latency_by_token_bucket?.length" class="overflow-x-auto">
        <table class="w-full text-xs border-collapse font-mono tabular-nums">
          <thead>
            <tr class="border-b border-slate-200 text-slate-500 text-right">
              <th class="py-1.5 pr-2 font-medium text-left font-sans">Tranche tokens</th>
              <th class="py-1.5 px-2 font-medium">Requêtes hors cache</th>
              <th class="py-1.5 px-2 font-medium">P50 (ms)</th>
              <th class="py-1.5 pl-2 font-medium">P95 (ms)</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="tb in metrics.latency_by_token_bucket" :key="tb.bucket" class="border-b border-slate-100 last:border-0 text-right text-slate-700">
              <td class="py-1.5 pr-2 text-left font-semibold">{{ tb.bucket }} tok</td>
              <td class="py-1.5 px-2">{{ tb.count }}</td>
              <td class="py-1.5 px-2">{{ tb.p50_ms !== null ? `${tb.p50_ms.toFixed(1)} ms` : "—" }}</td>
              <td class="py-1.5 pl-2">{{ tb.p95_ms !== null ? `${tb.p95_ms.toFixed(1)} ms` : "—" }}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>

    <!-- Dynamic Server Capacity & Multi-LLM FinOps Simulator -->
    <FinOpsSimulator
      :catalog="finopsCatalog"
      :metrics="metrics"
      :benchmark-p50-ms="recommendedBenchP50"
    />

    <!-- Adversarial gallery & Hybrid breakdown -->
    <section v-if="benchmarks.adversarial_examples?.length" class="bg-white border border-slate-200 rounded-xl p-5 space-y-4">
      <div class="flex flex-wrap items-center justify-between gap-2">
        <h2 class="text-sm font-semibold text-slate-900">Exemples adversariaux &amp; Répartition hybride bout-en-bout</h2>
        <span v-if="benchmarks.calibration" class="text-xs font-mono text-slate-500">
          ECE team : {{ benchmarks.calibration.team_ece_before }} → {{ benchmarks.calibration.team_ece_after }}
        </span>
      </div>
      <div v-if="benchmarks.hybrid_pipeline" class="grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs">
        <div class="rounded-lg border border-emerald-200 bg-emerald-50 px-3 py-2">
          <div class="text-emerald-800 font-medium">AUTO_ROUTE</div>
          <div class="font-mono font-semibold text-emerald-950 text-sm tabular-nums">
            {{ pct(benchmarks.hybrid_pipeline.auto_route_rate) }} · acc {{ pct(benchmarks.hybrid_pipeline.auto_route_team_accuracy) }}
          </div>
        </div>
        <div class="rounded-lg border border-red-200 bg-red-50 px-3 py-2">
          <div class="text-red-800 font-medium">PRIORITY_ESCALATION</div>
          <div class="font-mono font-semibold text-red-950 text-sm tabular-nums">
            {{ pct(benchmarks.hybrid_pipeline.priority_escalation_rate) }}
          </div>
        </div>
        <div class="rounded-lg border border-amber-200 bg-amber-50 px-3 py-2">
          <div class="text-amber-800 font-medium">HUMAN_TRIAGE (zone grise)</div>
          <div class="font-mono font-semibold text-amber-950 text-sm tabular-nums">
            {{ pct(benchmarks.hybrid_pipeline.human_triage_rate) }}
          </div>
        </div>
      </div>
      <p v-if="benchmarks.hybrid_pipeline" class="text-[11px] text-slate-500">
        La part élevée de <span class="font-mono">PRIORITY_ESCALATION</span> reflète la sur-représentation volontaire des cas critiques/pièges dans le lot de test gelé.
      </p>
      <div class="grid grid-cols-1 md:grid-cols-2 gap-3">
        <div v-for="ex in benchmarks.adversarial_examples" :key="ex.title" class="rounded-lg border border-slate-200 p-3.5 text-xs space-y-1.5">
          <div class="font-semibold text-slate-900">{{ ex.title }}</div>
          <template v-if="ex.model_team">
            <div class="text-slate-500 font-mono">
              TF-IDF : {{ ex.baseline_team }} ({{ ex.baseline_priority }})
            </div>
            <div class="text-slate-800 font-mono">
              mmBERT : <strong>{{ ex.model_team }}</strong> ({{ ((ex.model_team_prob ?? 0) * 100).toFixed(1) }} %) · {{ ex.model_priority }} · churn={{ ((ex.model_churn_prob ?? 0) * 100).toFixed(0) }}% · legal={{ ((ex.model_legal_prob ?? 0) * 100).toFixed(0) }}%
            </div>
          </template>
          <template v-else>
            <div class="text-slate-500"><span class="font-medium text-rose-700">Avant :</span> {{ ex.before }}</div>
            <div class="text-slate-700"><span class="font-medium text-emerald-700">Après :</span> {{ ex.after }}</div>
          </template>
        </div>
      </div>
    </section>
  </div>
</template>
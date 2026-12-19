<script setup lang="ts">
import { computed, ref, watch } from "vue";
import type { FinOpsCatalog, LlmProviderPricing, MetricsSummary } from "../types";

const props = defineProps<{
  catalog: FinOpsCatalog | null;
  metrics: MetricsSummary | null;
  benchmarkP50Ms?: number | null;
}>();

const SECONDS_PER_MONTH = 2_592_000;

const monthlyVolume = ref(1_000_000);
const avgTicketTokens = ref(
  props.catalog?.assumptions?.default_ticket_tokens ?? props.catalog?.default_ticket_tokens ?? 250
);
const usePromptCache = ref(false);
const latencyRegime = ref<"live_p50" | "live_p95" | "short_bucket">("live_p50");

watch(
  () => props.catalog,
  (cat) => {
    if (cat) {
      avgTicketTokens.value = cat.assumptions?.default_ticket_tokens ?? cat.default_ticket_tokens ?? 250;
    }
  }
);

const concurrency = computed(() => props.metrics?.runtime_health?.max_concurrent_inferences ?? 1);
const safeLoadRatio = computed(
  () => props.catalog?.assumptions?.safe_load_ratio ?? props.catalog?.default_safe_load_ratio ?? 0.7
);
const liveSamples = computed(() => props.metrics?.all_time.latency_samples ?? 0);

const shortBucketP50 = computed(() => {
  const b = props.metrics?.latency_by_token_bucket?.find((x) => x.bucket === "<=128");
  return b?.p50_ms ?? null;
});

const effectiveLatencyMs = computed(() => {
  if (latencyRegime.value === "live_p95" && props.metrics?.all_time.latency_p95_ms) {
    return props.metrics.all_time.latency_p95_ms;
  }
  if (latencyRegime.value === "short_bucket" && shortBucketP50.value) {
    return shortBucketP50.value;
  }
  if (props.metrics?.all_time.latency_p50_ms) {
    return props.metrics.all_time.latency_p50_ms;
  }
  return props.benchmarkP50Ms ?? 80.0;
});

const isUsingBenchmarkFallback = computed(() => {
  if (latencyRegime.value === "short_bucket") return shortBucketP50.value === null;
  if (latencyRegime.value === "live_p95") return !props.metrics?.all_time.latency_p95_ms;
  return !props.metrics?.all_time.latency_p50_ms;
});

const maxRpsPerNode = computed(() => {
  const latS = Math.max(0.001, effectiveLatencyMs.value / 1000.0);
  return concurrency.value / latS;
});

const safeMonthlyCapacityPerNode = computed(() =>
  Math.max(1, Math.floor(maxRpsPerNode.value * SECONDS_PER_MONTH * safeLoadRatio.value))
);

const safeDailyCapacityPerNode = computed(() => Math.floor(safeMonthlyCapacityPerNode.value / 30));

const requiredNodes = computed(() =>
  Math.max(1, Math.ceil(monthlyVolume.value / safeMonthlyCapacityPerNode.value))
);

const clusterUtilizationPct = computed(() => {
  const totalCap = requiredNodes.value * safeMonthlyCapacityPerNode.value;
  return Math.min(100, Math.round((monthlyVolume.value / Math.max(1, totalCap)) * 100));
});

const nodeMonthlyCostEur = computed(() => props.catalog?.self_hosted.monthly_cost_eur ?? 31.49);
const totalSelfHostedEur = computed(() => requiredNodes.value * nodeMonthlyCostEur.value);

function costPerMillionEur(p: LlmProviderPricing): number {
  const cat = props.catalog;
  if (!cat) return 0;
  const sysTok =
    cat.assumptions?.default_system_prompt_tokens ?? cat.default_system_prompt_tokens ?? 500;
  const outTok = cat.assumptions?.default_output_tokens ?? cat.default_output_tokens ?? 120;
  const uplift = 1 + (p.eu_residency_uplift_pct ?? 0) / 100;

  let sysInputUsd: number;
  if (usePromptCache.value && p.cached_input_usd_per_1m !== undefined && p.cached_input_usd_per_1m !== null) {
    sysInputUsd = sysTok * p.cached_input_usd_per_1m;
  } else if (usePromptCache.value && p.supports_prompt_caching) {
    sysInputUsd = sysTok * p.input_usd_per_1m * (1 - (p.cached_input_discount ?? 0));
  } else {
    sysInputUsd = sysTok * p.input_usd_per_1m;
  }
  const ticketInputUsd = avgTicketTokens.value * p.input_usd_per_1m;
  const outputUsd = outTok * p.output_usd_per_1m;
  return (sysInputUsd + ticketInputUsd + outputUsd) * uplift * cat.eur_per_usd;
}

const providerRows = computed(() => {
  const list = props.catalog?.llm_providers ?? [];
  return list.map((p) => {
    const perM = costPerMillionEur(p);
    const monthly = (monthlyVolume.value / 1_000_000) * perM;
    const annualSavings = (monthly - totalSelfHostedEur.value) * 12;
    const breakEven = perM > 0 ? Math.ceil((nodeMonthlyCostEur.value / perM) * 1_000_000) : null;
    return {
      ...p,
      perMillionEur: perM,
      monthlyEur: monthly,
      annualSavingsEur: annualSavings,
      breakEvenTickets: breakEven
    };
  });
});

function fmtInt(val: number): string {
  return Math.round(val).toLocaleString("fr-FR");
}

function fmtEur(val: number): string {
  if (val >= 100) return `${Math.round(val).toLocaleString("fr-FR")} €`;
  return `${val.toFixed(2).replace(".", ",")} €`;
}
</script>

<template>
  <section class="bg-white border border-slate-200 rounded-xl p-5 space-y-5">
    <div class="flex flex-wrap items-start justify-between gap-3">
      <div>
        <h2 class="text-sm font-semibold text-slate-900">Capacité serveur réelle &amp; Simulateur FinOps multi-LLM</h2>
        <p class="text-xs text-slate-500 mt-0.5">
          Dimensionnement honnête à {{ Math.round(safeLoadRatio * 100) }} % de charge sûre · auto-scaling automatique au-delà de 1 nœud.
        </p>
      </div>
      <div class="flex flex-wrap gap-1.5 text-[11px]">
        <button
          type="button"
          class="px-2.5 py-1 rounded-md border font-medium"
          :class="latencyRegime === 'live_p50' ? 'bg-slate-900 text-white border-slate-900' : 'bg-white text-slate-600 border-slate-200'"
          @click="latencyRegime = 'live_p50'"
        >
          Live P50
        </button>
        <button
          type="button"
          class="px-2.5 py-1 rounded-md border font-medium"
          :class="latencyRegime === 'live_p95' ? 'bg-slate-900 text-white border-slate-900' : 'bg-white text-slate-600 border-slate-200'"
          @click="latencyRegime = 'live_p95'"
        >
          Live P95
        </button>
        <button
          type="button"
          class="px-2.5 py-1 rounded-md border font-medium"
          :class="latencyRegime === 'short_bucket' ? 'bg-slate-900 text-white border-slate-900' : 'bg-white text-slate-600 border-slate-200'"
          @click="latencyRegime = 'short_bucket'"
        >
          Tickets courts (≤128)
        </button>
      </div>
    </div>

    <!-- Server capacity KPI strip -->
    <div class="grid grid-cols-2 lg:grid-cols-4 gap-3 text-xs">
      <div class="rounded-lg border border-slate-200 bg-slate-50 p-3">
        <div class="text-slate-500">Latence retenue</div>
        <div class="text-lg font-semibold font-mono text-slate-900 mt-0.5 tabular-nums">
          {{ effectiveLatencyMs.toFixed(1) }} ms
        </div>
        <div class="text-[10px] text-slate-500 mt-0.5">
          {{ isUsingBenchmarkFallback ? "Estimation benchmark" : `${liveSamples} éch. live` }}
        </div>
      </div>
      <div class="rounded-lg border border-slate-200 bg-slate-50 p-3">
        <div class="text-slate-500">Débit max / nœud</div>
        <div class="text-lg font-semibold font-mono text-slate-900 mt-0.5 tabular-nums">
          {{ maxRpsPerNode.toFixed(2) }} req/s
        </div>
        <div class="text-[10px] text-slate-500 mt-0.5">
          {{ fmtInt(safeDailyCapacityPerNode) }} / jour (à {{ Math.round(safeLoadRatio * 100) }} %)
        </div>
      </div>
      <div class="rounded-lg border border-slate-200 bg-slate-50 p-3">
        <div class="text-slate-500">Capacité sûre (1 nœud)</div>
        <div class="text-lg font-semibold font-mono text-slate-900 mt-0.5 tabular-nums">
          {{ (safeMonthlyCapacityPerNode / 1_000_000).toFixed(2) }} M / mois
        </div>
        <div class="text-[10px] text-slate-500 mt-0.5">
          {{ concurrency }} worker actif
        </div>
      </div>
      <div
        class="rounded-lg border p-3"
        :class="requiredNodes > 1 ? 'border-amber-300 bg-amber-50' : 'border-emerald-200 bg-emerald-50'"
      >
        <div :class="requiredNodes > 1 ? 'text-amber-800' : 'text-emerald-800'">Cluster requis</div>
        <div
          class="text-lg font-semibold font-mono mt-0.5 tabular-nums"
          :class="requiredNodes > 1 ? 'text-amber-950' : 'text-emerald-950'"
        >
          {{ requiredNodes }} serveur{{ requiredNodes > 1 ? "s" : "" }} · {{ fmtEur(totalSelfHostedEur) }}
        </div>
        <div class="text-[10px] mt-0.5" :class="requiredNodes > 1 ? 'text-amber-700' : 'text-emerald-700'">
          Charge cluster : {{ clusterUtilizationPct }} %
        </div>
      </div>
    </div>

    <div
      v-if="!isUsingBenchmarkFallback && liveSamples < 30"
      class="rounded-md border border-amber-200 bg-amber-50 px-3 py-2 text-[11px] text-amber-900"
    >
      Échantillon live limité ({{ liveSamples }} requêtes &lt; 30) : les percentiles peuvent être influencés par les tests longs. Utilisez le bouton <strong>Tickets courts (≤128)</strong> pour estimer le débit nominal.
    </div>

    <!-- Sliders -->
    <div class="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
      <div class="space-y-1.5">
        <div class="flex justify-between">
          <label for="finops-vol" class="font-medium text-slate-700">Volume mensuel</label>
          <span class="font-mono font-semibold text-slate-900 tabular-nums">{{ fmtInt(monthlyVolume) }} tickets / mois</span>
        </div>
        <input
          id="finops-vol"
          v-model.number="monthlyVolume"
          type="range"
          min="50000"
          max="20000000"
          step="50000"
          class="w-full accent-slate-900"
        />
      </div>

      <div class="space-y-1.5">
        <div class="flex justify-between">
          <label for="finops-tok" class="font-medium text-slate-700">Taille moyenne d'un ticket</label>
          <span class="font-mono font-semibold text-slate-900 tabular-nums">{{ avgTicketTokens }} tokens</span>
        </div>
        <input
          id="finops-tok"
          v-model.number="avgTicketTokens"
          type="range"
          min="50"
          max="800"
          step="10"
          class="w-full accent-slate-900"
        />
      </div>
    </div>

    <div v-if="catalog" class="flex flex-wrap items-center justify-between gap-2 text-xs">
      <label class="inline-flex items-center gap-2 cursor-pointer select-none text-slate-700">
        <input v-model="usePromptCache" type="checkbox" class="rounded border-slate-300 text-slate-900" />
        <span>Activer le <strong>Prompt Caching LLM</strong> sur le prompt système ({{ catalog.assumptions?.default_system_prompt_tokens ?? catalog.default_system_prompt_tokens ?? 500 }} tok)</span>
      </label>
      <span class="text-[11px] text-slate-400 font-mono">
        Tarifs réf. {{ catalog.pricing_updated_at }} · {{ catalog.eur_per_usd }} €/$ · sortie {{ catalog.assumptions?.default_output_tokens ?? catalog.default_output_tokens ?? 120 }} tok
      </span>
    </div>

    <!-- Comparison Table -->
    <div v-if="catalog" class="overflow-x-auto">
      <table class="w-full text-xs border-collapse font-mono tabular-nums">
        <thead>
          <tr class="border-b border-slate-200 text-slate-500 text-right">
            <th class="py-2 pr-2 font-medium text-left font-sans">Solution / Modèle</th>
            <th class="py-2 px-2 font-medium text-left font-sans">Catégorie</th>
            <th class="py-2 px-2 font-medium">Coût / 1M tkt</th>
            <th class="py-2 px-2 font-medium">Coût mensuel</th>
            <th class="py-2 px-2 font-medium">Break-even</th>
            <th class="py-2 pl-2 font-medium">Économie / an</th>
          </tr>
        </thead>
        <tbody>
          <tr class="border-b border-emerald-200 bg-emerald-50/70 font-semibold text-emerald-950 text-right">
            <td class="py-2 pr-2 text-left font-sans">
              {{ catalog.self_hosted.label }}
              <span class="ml-1.5 px-1.5 py-0.5 rounded bg-emerald-600 text-white text-[10px]">
                {{ requiredNodes }} nœud{{ requiredNodes > 1 ? "s" : "" }}
              </span>
            </td>
            <td class="py-2 px-2 text-left font-sans text-emerald-800">{{ catalog.self_hosted.hosting_region }}</td>
            <td class="py-2 px-2">0 € marg.</td>
            <td class="py-2 px-2">{{ fmtEur(totalSelfHostedEur) }}</td>
            <td class="py-2 px-2">—</td>
            <td class="py-2 pl-2">Référence</td>
          </tr>
          <tr
            v-for="row in providerRows"
            :key="row.id"
            class="border-b border-slate-100 last:border-0 text-right text-slate-700"
          >
            <td class="py-2 pr-2 text-left font-sans">
              <a
                :href="row.source_url"
                target="_blank"
                rel="noopener noreferrer"
                class="font-medium text-slate-900 hover:underline"
              >
                {{ row.provider }} {{ row.model }}
              </a>
            </td>
            <td class="py-2 px-2 text-left font-sans text-slate-500">{{ row.tier }}</td>
            <td class="py-2 px-2">{{ fmtEur(row.perMillionEur) }}</td>
            <td class="py-2 px-2 font-semibold">{{ fmtEur(row.monthlyEur) }}</td>
            <td class="py-2 px-2 text-slate-500">
              {{ row.breakEvenTickets ? `${fmtInt(row.breakEvenTickets)} / mois` : "—" }}
            </td>
            <td
              class="py-2 pl-2 font-semibold"
              :class="row.annualSavingsEur >= 0 ? 'text-emerald-700' : 'text-amber-700'"
            >
              {{ row.annualSavingsEur >= 0 ? "+" : "" }}{{ fmtEur(row.annualSavingsEur) }}
            </td>
          </tr>
        </tbody>
      </table>
    </div>
    <p v-else class="text-xs text-slate-500 italic">
      Catalogue tarifaire multi-LLM temporairement indisponible (`/v1/finops/catalog`).
    </p>
  </section>
</template>

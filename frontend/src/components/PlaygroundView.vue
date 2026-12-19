<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, watch } from "vue";
import { ApiRequestError, countTokens, fetchCapabilities, fetchExamples, submitTriage } from "../api";
import {
  TEAM_LABELS,
  type CapabilitiesPayload,
  type TicketExample,
  type TokenCountPayload,
  type TriageResponse
} from "../types";

const emit = defineEmits<{ (e: "open-benchmarks"): void }>();

const capabilities = ref<CapabilitiesPayload | null>(null);
const tokenInfo = ref<TokenCountPayload | null>(null);
const examples = ref<TicketExample[]>([]);
const ticketText = ref("");
const selectedChannel = ref("web_form");
const bypassCache = ref(false);
const loading = ref(false);
const result = ref<TriageResponse | null>(null);
const rateLimitInfo = ref<string | null>(null);
const showInspector = ref(false);
const copiedCurl = ref(false);

const errorBanner = ref<{ status: number; title: string; detail: string } | null>(null);
const cooldownSeconds = ref(0);
let cooldownTimer: ReturnType<typeof setInterval> | null = null;
let countTimer: ReturnType<typeof setTimeout> | null = null;
let countAbort: AbortController | null = null;

const maxChars = computed(() => capabilities.value?.max_text_chars ?? 4000);
const maxInputTokens = computed(() => capabilities.value?.max_input_tokens ?? null);
const charCount = computed(() => ticketText.value.length);

function estimateTokensLocal(text: string): number {
  const t = text.trim();
  if (!t) return 0;
  return Math.max(t.split(/\s+/).length, Math.floor(t.length / 3.8));
}

const displayedRawTokens = computed(() =>
  tokenInfo.value ? tokenInfo.value.raw_tokens : estimateTokensLocal(ticketText.value)
);
const displayedEffectiveTokens = computed(() =>
  tokenInfo.value ? tokenInfo.value.effective_tokens : displayedRawTokens.value
);
const exceedsTokenLimit = computed(() =>
  maxInputTokens.value !== null && displayedEffectiveTokens.value > maxInputTokens.value
);
const tokenOverflow = computed(() =>
  maxInputTokens.value !== null ? Math.max(0, displayedEffectiveTokens.value - maxInputTokens.value) : 0
);
const tokenRatioPct = computed(() => {
  if (!maxInputTokens.value || maxInputTokens.value <= 0) return 0;
  return Math.min(100, Math.round((displayedEffectiveTokens.value / maxInputTokens.value) * 100));
});
const tokenBarClass = computed(() => {
  if (exceedsTokenLimit.value) return "bg-red-600";
  if (tokenRatioPct.value >= 85) return "bg-amber-500";
  return "bg-emerald-600";
});

const isTextValid = computed(
  () =>
    ticketText.value.trim().length > 0 &&
    charCount.value <= maxChars.value &&
    !exceedsTokenLimit.value
);
const canSubmit = computed(() => isTextValid.value && !loading.value && cooldownSeconds.value === 0);

watch(ticketText, (val) => {
  if (countTimer) clearTimeout(countTimer);
  if (countAbort) {
    countAbort.abort();
    countAbort = null;
  }
  if (!val.trim()) {
    tokenInfo.value = null;
    return;
  }
  countTimer = setTimeout(async () => {
    const controller = new AbortController();
    countAbort = controller;
    try {
      tokenInfo.value = await countTokens(val, controller.signal);
    } catch (err) {
      if ((err as { name?: string })?.name === "AbortError") return;
      // Silent conservative fallback if /v1/tokens/count is unavailable or rate-limited
      const est = estimateTokensLocal(val);
      const limit = maxInputTokens.value ?? est + 1;
      tokenInfo.value = {
        raw_tokens: est,
        effective_tokens: est,
        max_input_tokens: limit,
        exceeds_limit: maxInputTokens.value !== null && est > maxInputTokens.value,
        hygiene_applied: []
      };
    }
  }, 250);
});

const curlCommand = computed(() => {
  const safeBody = JSON.stringify({
    text: ticketText.value.trim(),
    channel: selectedChannel.value,
    bypass_cache: bypassCache.value
  });
  return `curl -sS -X POST "${window.location.origin}/v1/triage" \\\n  -H "Content-Type: application/json" \\\n  -d '${safeBody}'`;
});

function startCooldown(seconds: number) {
  if (cooldownTimer) clearInterval(cooldownTimer);
  cooldownSeconds.value = Math.max(1, seconds);
  cooldownTimer = setInterval(() => {
    if (cooldownSeconds.value <= 1) {
      cooldownSeconds.value = 0;
      if (cooldownTimer) {
        clearInterval(cooldownTimer);
        cooldownTimer = null;
      }
      errorBanner.value = null;
    } else {
      cooldownSeconds.value -= 1;
    }
  }, 1000);
}

async function runTriage() {
  if (!canSubmit.value) return;
  loading.value = true;
  errorBanner.value = null;
  try {
    const resp = await submitTriage({
      text: ticketText.value,
      channel: selectedChannel.value,
      bypassCache: bypassCache.value
    });
    result.value = resp.data;
    if (resp.rateLimitRemaining !== null && resp.rateLimitLimit !== null) {
      rateLimitInfo.value = `${resp.rateLimitRemaining}/${resp.rateLimitLimit} req`;
    }
  } catch (err) {
    if (err instanceof ApiRequestError) {
      errorBanner.value = {
        status: err.info.status,
        title: err.info.title,
        detail: err.info.detail
      };
      if ((err.info.status === 429 || err.info.status === 503) && err.info.retryAfterSeconds > 0) {
        startCooldown(err.info.retryAfterSeconds);
      }
    } else {
      errorBanner.value = {
        status: 0,
        title: "Erreur réseau",
        detail: "Le serveur est temporairement injoignable. Vérifiez votre connexion."
      };
    }
  } finally {
    loading.value = false;
  }
}

function selectExample(ex: TicketExample) {
  ticketText.value = ex.text;
  selectedChannel.value = ex.channel || "web_form";
  void runTriage();
}

async function copyCurl() {
  try {
    await navigator.clipboard.writeText(curlCommand.value);
    copiedCurl.value = true;
    setTimeout(() => (copiedCurl.value = false), 2000);
  } catch {
    copiedCurl.value = false;
  }
}

function statusBadgeClass(status: string): string {
  if (status === "PRIORITY_ESCALATION") return "bg-red-50 text-red-700 border-red-200";
  if (status === "HUMAN_TRIAGE") return "bg-amber-50 text-amber-800 border-amber-200";
  return "bg-emerald-50 text-emerald-700 border-emerald-200";
}

function priorityBadgeClass(prio: string): string {
  if (prio === "P1") return "bg-red-600 text-white";
  if (prio === "P2") return "bg-orange-500 text-white";
  if (prio === "P3") return "bg-slate-700 text-white";
  return "bg-slate-200 text-slate-700";
}

function stageLabel(stage: string): string {
  if (stage === "STAGE_1_DETERMINISTIC") return "Stage 1 · Déterministe";
  if (stage === "STAGE_1_FALLBACK") return "Stage 1 · Fallback dégradé";
  if (stage === "STAGE_2_STUB_DEV") return "Stage 2 · Stub (dev)";
  return "Stage 2 · mmBERT CPU";
}

onMounted(async () => {
  try {
    capabilities.value = await fetchCapabilities();
  } catch {
    capabilities.value = null;
  }
  try {
    examples.value = await fetchExamples();
  } catch {
    examples.value = [];
  }
});

onBeforeUnmount(() => {
  if (cooldownTimer) clearInterval(cooldownTimer);
  if (countTimer) clearTimeout(countTimer);
  if (countAbort) countAbort.abort();
});
</script>

<template>
  <div class="space-y-6">
    <!-- Example selector -->
    <section aria-label="Scénarios de démonstration">
      <div class="flex items-center justify-between mb-2">
        <h2 class="text-sm font-semibold text-slate-800">8 scénarios pièges prêts à tester</h2>
        <span class="text-xs text-slate-500">Cliquez pour analyser immédiatement</span>
      </div>
      <div class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2.5">
        <button
          v-for="ex in examples"
          :key="ex.id"
          type="button"
          class="text-left p-3 rounded-lg border border-slate-200 bg-white hover:border-slate-400 hover:bg-slate-50 transition-colors disabled:opacity-50"
          :disabled="loading || cooldownSeconds > 0"
          @click="selectExample(ex)"
        >
          <div class="flex items-center justify-between gap-2 mb-1">
            <span class="text-xs font-medium text-slate-500 truncate">{{ ex.category }}</span>
          </div>
          <div class="text-sm font-medium text-slate-900 leading-snug">{{ ex.title }}</div>
          <p class="text-xs text-slate-500 mt-1 line-clamp-2">{{ ex.description }}</p>
        </button>
      </div>
    </section>

    <!-- Rate limit / Error banner -->
    <div
      v-if="errorBanner"
      role="alert"
      class="rounded-lg border px-4 py-3 text-sm"
      :class="errorBanner.status === 429 || errorBanner.status === 503 ? 'bg-amber-50 border-amber-300 text-amber-900' : 'bg-red-50 border-red-200 text-red-900'"
    >
      <div class="flex flex-wrap items-center justify-between gap-2">
        <div>
          <strong class="font-semibold">HTTP {{ errorBanner.status || "—" }} · {{ errorBanner.title }}</strong>
          <p class="text-xs mt-0.5">{{ errorBanner.detail }}</p>
        </div>
        <div class="flex items-center gap-3 shrink-0">
          <span v-if="cooldownSeconds > 0" class="font-mono text-xs font-semibold bg-white px-2.5 py-1 rounded border border-amber-300 tabular-nums">
            Reprise dans {{ cooldownSeconds }}s
          </span>
          <button
            v-if="errorBanner.status === 429 || errorBanner.status === 503"
            type="button"
            class="text-xs font-medium underline underline-offset-2"
            @click="emit('open-benchmarks')"
          >
            Consulter les preuves ML
          </button>
        </div>
      </div>
    </div>

    <!-- Main two-column workspace -->
    <div class="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
      <!-- Input Panel -->
      <section class="lg:col-span-5 bg-white border border-slate-200 rounded-xl p-5 space-y-4">
        <div class="flex items-center justify-between gap-2">
          <div class="flex items-center gap-2 flex-wrap">
            <label for="ticket-input" class="text-sm font-semibold text-slate-900">Ticket client</label>
            <span
              v-if="maxInputTokens !== null"
              class="text-[11px] font-mono px-2 py-0.5 rounded bg-slate-100 text-slate-600 border border-slate-200"
            >
              Contexte max : {{ maxInputTokens }} tokens
            </span>
          </div>
          <select
            v-model="selectedChannel"
            class="text-xs border border-slate-200 rounded-md px-2 py-1 bg-slate-50 text-slate-700"
            aria-label="Canal d'origine"
          >
            <option value="web_form">Formulaire web</option>
            <option value="email">Email</option>
            <option value="chat">Chat</option>
            <option value="api">API</option>
          </select>
        </div>

        <textarea
          id="ticket-input"
          v-model="ticketText"
          rows="7"
          placeholder="Saisissez un ticket en français, anglais, espagnol ou arabe…"
          class="w-full rounded-lg border px-3 py-2.5 text-sm text-slate-900 placeholder:text-slate-400 focus:outline-none focus:ring-2 resize-y"
          :class="
            exceedsTokenLimit
              ? 'border-red-500 focus:ring-red-500/20 focus:border-red-600'
              : 'border-slate-300 focus:ring-slate-900/15 focus:border-slate-500'
          "
        />

        <!-- Real-time token gauge driven by /v1/capabilities & /v1/tokens/count -->
        <div v-if="maxInputTokens !== null" class="space-y-1.5">
          <div class="flex items-center justify-between text-[11px] font-mono tabular-nums">
            <span :class="exceedsTokenLimit ? 'text-red-700 font-semibold' : 'text-slate-600'">
              {{ displayedEffectiveTokens }} / {{ maxInputTokens }} tokens
            </span>
            <span
              v-if="tokenInfo && tokenInfo.hygiene_applied.length > 0"
              class="text-emerald-700 font-sans"
            >
              Après hygiène email ({{ tokenInfo.raw_tokens }} bruts)
            </span>
          </div>
          <div class="h-1.5 w-full bg-slate-100 rounded-full overflow-hidden">
            <div
              class="h-full rounded-full transition-all duration-200"
              :class="tokenBarClass"
              :style="{ width: `${tokenRatioPct}%` }"
            />
          </div>
          <p v-if="exceedsTokenLimit" class="text-xs text-red-700 font-medium">
            Vous dépassez la limite de {{ maxInputTokens }} tokens de {{ tokenOverflow }} token{{ tokenOverflow > 1 ? "s" : "" }}.
          </p>
          <div v-if="tokenInfo && tokenInfo.hygiene_applied.length > 0" class="flex flex-wrap gap-1.5">
            <span
              v-for="tag in tokenInfo.hygiene_applied"
              :key="tag"
              class="px-2 py-0.5 rounded text-[10px] font-mono bg-emerald-50 text-emerald-700 border border-emerald-200"
            >
              {{ tag }}
            </span>
          </div>
        </div>

        <div class="flex items-center justify-between text-xs text-slate-500">
          <label class="inline-flex items-center gap-2 cursor-pointer select-none">
            <input v-model="bypassCache" type="checkbox" class="rounded border-slate-300 text-slate-900" />
            <span>Forcer l'inférence fraîche (hors cache)</span>
          </label>
          <span class="font-mono tabular-nums" :class="charCount > maxChars ? 'text-red-600 font-semibold' : ''">
            {{ charCount }} / {{ maxChars }}
          </span>
        </div>

        <div class="flex items-center justify-between gap-3 pt-1">
          <button
            type="button"
            class="flex-1 bg-slate-900 hover:bg-slate-800 text-white text-sm font-medium px-4 py-2.5 rounded-lg transition-colors disabled:opacity-40 disabled:cursor-not-allowed"
            :disabled="!canSubmit"
            @click="runTriage"
          >
            <span v-if="loading">Analyse en cours…</span>
            <span v-else-if="cooldownSeconds > 0">Patientez {{ cooldownSeconds }}s</span>
            <span v-else>Analyser le ticket</span>
          </button>
          <span v-if="rateLimitInfo" class="text-xs font-mono text-slate-500 tabular-nums shrink-0">
            Quota {{ rateLimitInfo }}
          </span>
        </div>
      </section>

      <!-- Result Panel -->
      <section class="lg:col-span-7 bg-white border border-slate-200 rounded-xl p-5 min-h-[340px]">
        <div v-if="!result" class="h-full min-h-[280px] flex flex-col items-center justify-center text-center text-slate-500 px-6">
          <p class="text-sm font-medium text-slate-700">Aucune décision affichée</p>
          <p class="text-xs mt-1 max-w-sm">
            Sélectionnez l'un des 8 scénarios pièges ci-dessus ou saisissez un message libre pour visualiser la décision, les probabilités par équipe et la latence CPU.
          </p>
        </div>

        <div v-else class="space-y-5">
          <!-- Verdict header -->
          <div class="flex flex-wrap items-start justify-between gap-3 pb-4 border-b border-slate-100">
            <div>
              <div class="flex items-center gap-2 flex-wrap">
                <span class="inline-flex items-center px-2.5 py-1 rounded-md text-xs font-semibold border" :class="statusBadgeClass(result.status)">
                  {{ result.status }}
                </span>
                <span class="inline-flex items-center px-2 py-0.5 rounded text-xs font-bold font-mono" :class="priorityBadgeClass(result.priority)">
                  {{ result.priority }}
                </span>
                <span class="inline-flex items-center px-2 py-0.5 rounded text-xs font-medium bg-slate-100 text-slate-700 border border-slate-200">
                  {{ stageLabel(result.stage) }}
                </span>
                <span
                  v-if="result.inference_backend"
                  class="inline-flex items-center px-2 py-0.5 rounded text-xs font-mono bg-slate-50 text-slate-600 border border-slate-200"
                >
                  {{ result.inference_backend }}
                </span>
                <span v-if="result.latency.cache_hit" class="inline-flex items-center px-2 py-0.5 rounded text-xs font-medium bg-sky-50 text-sky-700 border border-sky-200">
                  Cache LRU
                </span>
                <span
                  v-if="result.status === 'PRIORITY_ESCALATION' && result.team_needs_confirmation"
                  class="inline-flex items-center px-2 py-0.5 rounded text-xs font-medium bg-amber-50 text-amber-800 border border-amber-300"
                >
                  Équipe à confirmer lors de l'escalade
                </span>
              </div>
              <h3 class="text-xl font-semibold text-slate-900 mt-2">
                {{ TEAM_LABELS[result.primary_team] }}
              </h3>
              <p class="text-xs text-slate-500 mt-0.5">
                Marge top-1 / top-2 : <span class="font-mono font-medium text-slate-700 tabular-nums">{{ (result.top_margin * 100).toFixed(1) }} %</span>
                · Langue : <span class="font-mono uppercase font-medium text-slate-700">{{ result.language }}</span>
                ({{ (result.language_confidence * 100).toFixed(0) }} %)
                <template v-if="result.max_input_tokens">
                  · Tokens : <span class="font-mono font-medium text-slate-700 tabular-nums">{{ result.effective_tokens ?? result.input_tokens }} / {{ result.max_input_tokens }}</span>
                </template>
              </p>
            </div>

            <div class="text-right">
              <div class="text-2xl font-semibold font-mono text-slate-900 tabular-nums">
                {{ result.latency.total_ms.toFixed(1) }} ms
              </div>
              <div class="text-[11px] text-slate-500 font-mono tabular-nums">
                S1 {{ result.latency.stage1_ms.toFixed(1) }} · Q {{ result.latency.queue_wait_ms.toFixed(1) }} · S2 {{ result.latency.stage2_ms.toFixed(1) }}
              </div>
            </div>
          </div>

          <!-- Critical flags -->
          <div class="flex flex-wrap gap-2">
            <span
              class="px-2.5 py-1 rounded-md text-xs font-medium border tabular-nums"
              :class="result.churn_risk.active ? 'bg-amber-50 text-amber-800 border-amber-300' : 'bg-slate-50 text-slate-500 border-slate-200'"
            >
              Churn : {{ result.churn_risk.active ? "OUI" : "non" }} ({{ (result.churn_risk.probability * 100).toFixed(0) }} %)
            </span>
            <span
              class="px-2.5 py-1 rounded-md text-xs font-medium border tabular-nums"
              :class="result.legal_escalation.active ? 'bg-red-50 text-red-700 border-red-300' : 'bg-slate-50 text-slate-500 border-slate-200'"
            >
              Juridique : {{ result.legal_escalation.active ? "OUI" : "non" }} ({{ (result.legal_escalation.probability * 100).toFixed(0) }} %)
            </span>
            <span
              class="px-2.5 py-1 rounded-md text-xs font-medium border tabular-nums"
              :class="result.hostility_abuse.active ? 'bg-rose-50 text-rose-700 border-rose-300' : 'bg-slate-50 text-slate-500 border-slate-200'"
            >
              Hostilité : {{ result.hostility_abuse.active ? "OUI" : "non" }} ({{ (result.hostility_abuse.probability * 100).toFixed(0) }} %)
            </span>
            <span
              v-if="result.pii_types_detected.length > 0"
              class="px-2.5 py-1 rounded-md text-xs font-medium bg-indigo-50 text-indigo-700 border border-indigo-200"
            >
              PII masquées : {{ result.pii_types_detected.join(", ") }}
            </span>
            <span
              v-for="tag in result.hygiene_applied ?? []"
              :key="`res-${tag}`"
              class="px-2.5 py-1 rounded-md text-xs font-mono bg-emerald-50 text-emerald-700 border border-emerald-200"
            >
              {{ tag }}
            </span>
          </div>

          <!-- Team probabilities -->
          <div class="space-y-2">
            <h4 class="text-xs font-semibold text-slate-700 uppercase tracking-wide">Distribution par équipe</h4>
            <div v-for="entry in result.team_ranking" :key="entry.team" class="grid grid-cols-12 items-center gap-3 text-xs">
              <span class="col-span-4 sm:col-span-3 truncate font-medium text-slate-700">{{ TEAM_LABELS[entry.team] }}</span>
              <div class="col-span-6 sm:col-span-7 h-2.5 bg-slate-100 rounded-full overflow-hidden">
                <div
                  class="h-full rounded-full transition-all duration-300"
                  :class="entry.team === result.primary_team ? 'bg-slate-900' : 'bg-slate-300'"
                  :style="{ width: `${Math.max(1, entry.probability * 100)}%` }"
                />
              </div>
              <span class="col-span-2 text-right font-mono text-slate-600 tabular-nums">{{ (entry.probability * 100).toFixed(1) }} %</span>
            </div>
          </div>

          <!-- Explainability reasons -->
          <div class="bg-slate-50 rounded-lg border border-slate-200 p-3 text-xs text-slate-600 space-y-1">
            <div class="font-semibold text-slate-700">Motifs de décision</div>
            <div class="font-mono break-all text-[11px]">{{ result.decision_reasons.join(" · ") }}</div>
          </div>

          <!-- JSON / cURL inspector -->
          <div class="border-t border-slate-100 pt-3">
            <button
              type="button"
              class="text-xs font-medium text-slate-700 hover:text-slate-900 underline underline-offset-2"
              @click="showInspector = !showInspector"
            >
              {{ showInspector ? "Masquer" : "Afficher" }} l'inspecteur JSON &amp; commande cURL
            </button>

            <div v-if="showInspector" class="mt-3 space-y-3">
              <div>
                <div class="flex items-center justify-between mb-1">
                  <span class="text-xs font-medium text-slate-600">Commande cURL</span>
                  <button type="button" class="text-xs text-slate-600 hover:text-slate-900" @click="copyCurl">
                    {{ copiedCurl ? "Copié ✓" : "Copier" }}
                  </button>
                </div>
                <pre class="bg-slate-900 text-slate-100 rounded-lg p-3 text-[11px] font-mono overflow-x-auto">{{ curlCommand }}</pre>
              </div>
              <div>
                <span class="text-xs font-medium text-slate-600 block mb-1">Réponse JSON brute</span>
                <pre class="bg-slate-900 text-slate-100 rounded-lg p-3 text-[11px] font-mono overflow-x-auto max-h-64">{{ JSON.stringify(result, null, 2) }}</pre>
              </div>
            </div>
          </div>
        </div>
      </section>
    </div>
  </div>
</template>

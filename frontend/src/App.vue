<script setup lang="ts">
import { computed, onMounted, ref } from "vue";
import { fetchHealth } from "./api";
import BenchmarksView from "./components/BenchmarksView.vue";
import PlaygroundView from "./components/PlaygroundView.vue";

const activeTab = ref<"playground" | "benchmarks">("playground");
const modelVersion = ref<string>("chargement...");
const backendName = ref<string>("");

const backendFooterLabel = computed(() => {
  const b = backendName.value;
  if (b === "onnx_cpu_fp16") return "ONNX Runtime FP16 · 0 PyTorch";
  if (b === "onnx_cpu_fp32") return "ONNX Runtime FP32 · 0 PyTorch";
  if (b === "onnx_cpu_int8_dynamic") return "ONNX Runtime INT8 · 0 PyTorch";
  if (b === "mmbert_cpu") return "PyTorch CPU";
  if (b === "stub") return "Stub (dev)";
  return b || "chargement...";
});

onMounted(async () => {
  try {
    const h = await fetchHealth();
    modelVersion.value = h.model_version;
    backendName.value = h.backend;
  } catch {
    modelVersion.value = "indisponible";
  }
});
</script>

<template>
  <div class="min-h-screen flex flex-col bg-slate-50 text-slate-900">
    <!-- Top Header -->
    <header class="border-b border-slate-200 bg-white sticky top-0 z-20">
      <div class="max-w-6xl mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-4">
        <div class="flex items-center gap-3 min-w-0">
          <div class="w-8 h-8 rounded-md bg-slate-900 text-white flex items-center justify-center font-mono text-sm font-bold shrink-0">
            mB
          </div>
          <div class="min-w-0">
            <div class="flex items-center gap-2">
              <h1 class="font-semibold text-slate-900 tracking-tight truncate">mmBert-ticket-router</h1>
              <span class="hidden sm:inline-flex items-center px-2 py-0.5 rounded text-xs font-medium bg-emerald-50 text-emerald-700 border border-emerald-200">
                100 % local · CPU
              </span>
            </div>
            <p class="text-xs text-slate-500 truncate">
              Triage &amp; routage multi-équipes · modèle <span class="font-mono">{{ modelVersion }}</span>
            </p>
          </div>
        </div>

        <nav class="flex items-center bg-slate-100 p-1 rounded-lg border border-slate-200 shrink-0" aria-label="Navigation principale">
          <button
            type="button"
            class="px-3 py-1.5 rounded-md text-sm font-medium transition-colors"
            :class="activeTab === 'playground' ? 'bg-white text-slate-900 shadow-sm' : 'text-slate-600 hover:text-slate-900'"
            @click="activeTab = 'playground'"
          >
            Playground
          </button>
          <button
            type="button"
            class="px-3 py-1.5 rounded-md text-sm font-medium transition-colors"
            :class="activeTab === 'benchmarks' ? 'bg-white text-slate-900 shadow-sm' : 'text-slate-600 hover:text-slate-900'"
            @click="activeTab = 'benchmarks'"
          >
            Preuves ML &amp; FinOps
          </button>
        </nav>
      </div>
    </header>

    <!-- Main Content -->
    <main class="flex-1 max-w-6xl w-full mx-auto px-4 sm:px-6 py-6 sm:py-8">
      <div
        v-if="backendName === 'stub'"
        role="alert"
        class="mb-4 rounded-lg border-2 border-amber-400 bg-amber-50 px-4 py-3 text-sm text-amber-950 font-medium"
      >
        MODE DÉVELOPPEMENT STUB — Modèle neuronal mmBERT non chargé (réponses simulées par mots-clés).
      </div>

      <div class="mb-6 rounded-lg border border-slate-200 bg-white px-4 py-3 text-xs text-slate-600 flex flex-wrap items-center justify-between gap-2">
        <span>
          <strong>Confidentialité &amp; RGPD :</strong> aucun texte de ticket n'est stocké en base ou dans les journaux.
          Les motifs sensibles (IBAN, CB, email, téléphone, NIR) sont masqués en mémoire avant toute trace.
        </span>
        <span class="font-mono text-slate-500">
          backend={{ backendName || "..." }} · 0 API externe
        </span>
      </div>

      <PlaygroundView
        v-show="activeTab === 'playground'"
        @open-benchmarks="activeTab = 'benchmarks'"
      />
      <BenchmarksView v-if="activeTab === 'benchmarks'" />
    </main>

    <!-- Footer -->
    <footer class="border-t border-slate-200 bg-white mt-12">
      <div class="max-w-6xl mx-auto px-4 sm:px-6 py-4 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500">
        <span>Architecture Library-First · FastAPI · mmBERT-base ({{ backendFooterLabel }}) · SQLite WAL · Vue 3</span>
        <a href="/docs" class="font-medium text-slate-700 hover:text-slate-900 underline underline-offset-2">
          Documentation OpenAPI 3.1
        </a>
      </div>
    </footer>
  </div>
</template>

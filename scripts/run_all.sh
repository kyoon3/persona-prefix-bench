#!/usr/bin/env bash
# Full experiment grid on one GPU box.
#   APC on/off (server restarted each time) x layout (post_first/persona_first)
#   x concurrency x post length x trials
# Override with env vars, e.g.  CONCURRENCY="1 100" TRIALS=2 bash scripts/run_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL="${MODEL:-Qwen/Qwen2.5-7B-Instruct}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
GPU_UTIL="${GPU_UTIL:-0.90}"
POST_TOKENS="${POST_TOKENS:-512 1500 3000}"
PERSONAS="${PERSONAS:-100}"
# Concurrency-1 runs only measure prefill savings, and are by far the slowest part of the grid
# (requests go one at a time). 20 personas is enough there; set C1_PERSONAS=100 for the full count.
C1_PERSONAS="${C1_PERSONAS:-20}"
CONCURRENCY="${CONCURRENCY:-1 100}"
TRIALS="${TRIALS:-2}"
MAX_TOKENS="${MAX_TOKENS:-64}"
APC_MODES="${APC_MODES:-on off}"
# Extra flags passed to `vllm serve` as-is, e.g. to shrink KV for a pressure test:
#   EXTRA_SERVE_ARGS="--kv-cache-memory-bytes 107374182"
# or for KV offloading (check `vllm serve --help=all` on the installed version):
#   EXTRA_SERVE_ARGS="--kv-offloading-backend native --kv-offloading-size 8"
EXTRA_SERVE_ARGS="${EXTRA_SERVE_ARGS:-}"

mkdir -p results/raw results/logs
BASE="http://localhost:${PORT}"

wait_ready() {
  for _ in $(seq 1 180); do
    if curl -sf "${BASE}/health" >/dev/null; then return 0; fi
    # Fail fast if the server already died (bad flag etc.) instead of waiting 15 minutes.
    if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
      echo "server exited during startup; see ${log}" >&2; tail -5 "${log}" >&2; return 1
    fi
    sleep 5
  done
  echo "server did not become ready" >&2; return 1
}

offset=0
for apc in ${APC_MODES}; do
  if [[ "$apc" == "on" ]]; then APC_FLAG="--enable-prefix-caching"; else APC_FLAG="--no-enable-prefix-caching"; fi
  log="results/logs/server_apc_${apc}.log"
  echo "=== starting vLLM (APC ${apc}) -> ${log}"
  vllm serve "${MODEL}" --port "${PORT}" --max-model-len "${MAX_MODEL_LEN}" \
    --gpu-memory-utilization "${GPU_UTIL}" --enable-prompt-tokens-details ${APC_FLAG} ${EXTRA_SERVE_ARGS} \
    > "${log}" 2>&1 &
  SERVER_PID=$!
  trap 'kill ${SERVER_PID} 2>/dev/null || true' EXIT
  wait_ready
  nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv > "results/logs/nvidia_smi_apc_${apc}.csv" || true

  for layout in post_first persona_first; do
    for conc in ${CONCURRENCY}; do
      if [[ "$conc" == "1" ]]; then n_personas="${C1_PERSONAS}"; else n_personas="${PERSONAS}"; fi
      # A fresh trial offset per run so no run ever reuses another run's post (cache) text.
      python bench/run_bench.py --base-url "${BASE}" --model "${MODEL}" \
        --label "apc_${apc}" --layout "${layout}" --post-tokens ${POST_TOKENS} \
        --personas "${n_personas}" --trials "${TRIALS}" --trial-offset "${offset}" \
        --concurrency "${conc}" --max-tokens "${MAX_TOKENS}" \
        --out "results/raw/apc_${apc}_${layout}_c${conc}.jsonl"
      offset=$((offset + 100))
    done
  done

  # Cross-check with vLLM's own benchmark tool on the same token structure
  # (1 shared prefix of POST_TOKENS + a unique suffix per request), so third parties can
  # reproduce the effect with stock vLLM and our client can be compared against it.
  # --ready-check-timeout-sec 0 keeps it from sending a test request that would pre-warm the cache.
  if [[ "${XCHECK:-1}" == "1" ]]; then
    xconc="${XCHECK_CONC:-100}"
    for pt in ${POST_TOKENS}; do
      vllm bench serve --backend vllm --base-url "${BASE}" --endpoint /v1/completions \
        --model "${MODEL}" --dataset-name prefix_repetition \
        --prefix-repetition-prefix-len "${pt}" --prefix-repetition-suffix-len "${XCHECK_SUFFIX:-170}" \
        --prefix-repetition-num-prefixes 1 --prefix-repetition-output-len "${MAX_TOKENS}" \
        --num-prompts "${PERSONAS}" --max-concurrency "${xconc}" --ignore-eos --temperature 0 \
        --seed $((offset + pt)) --ready-check-timeout-sec 0 --disable-tqdm \
        --percentile-metrics ttft,tpot,e2el --metric-percentiles 50,90 \
        --save-result --result-dir results/vllm_bench \
        --result-filename "apc_${apc}_prefixrep_p${pt}_c${xconc}.json" \
        > "results/logs/vllm_bench_apc_${apc}_p${pt}.log" 2>&1 \
        || echo "WARN: vllm bench serve failed (see results/logs/vllm_bench_apc_${apc}_p${pt}.log)"
    done
    offset=$((offset + 100))
  fi

  # Extra condition: send persona 0 alone first so the post's KV is cached before the burst.
  # Compare against the plain post_first run at the same concurrency.
  if [[ "$apc" == "on" && "${WARMUP:-1}" == "1" ]]; then
    wconc="${WARMUP_CONC:-100}"
    python bench/run_bench.py --base-url "${BASE}" --model "${MODEL}" \
      --label "apc_${apc}" --layout post_first --post-tokens ${POST_TOKENS} \
      --personas "${PERSONAS}" --trials "${TRIALS}" --trial-offset "${offset}" \
      --concurrency "${wconc}" --max-tokens "${MAX_TOKENS}" --warmup-first \
      --out "results/raw/apc_${apc}_post_first_c${wconc}_warmup.jsonl"
    offset=$((offset + 100))
  fi

  kill "${SERVER_PID}"; wait "${SERVER_PID}" 2>/dev/null || true
  trap - EXIT
  sleep 10
done

python bench/analyze.py --raw results/raw --out results
echo "done. see results/summary.md and results/plots/"

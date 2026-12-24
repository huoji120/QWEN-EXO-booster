#!/usr/bin/env bash
set -euo pipefail

: "${QWEN_EXO_IMAGE:=qwen-exo-booster:sglang-v0.5.16-driver550}"
: "${QWEN_EXO_ENABLED:=1}"
: "${QWEN_EXO_CONTAINER:=qwen-exo-booster}"
: "${QWEN_EXO_HOST:=127.0.0.1}"
: "${QWEN_EXO_SERVED_MODEL_NAME:=duckgpt}"
: "${QWEN_EXO_SOURCE_PATH:=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}"
native_mode="${QWEN_EXO_NATIVE:-0}"
case "${native_mode}" in
  0|1) ;;
  *)
    echo "Invalid QWEN_EXO_NATIVE=${native_mode@Q}; expected 0 or 1." >&2
    exit 1
    ;;
esac
if [[ "${native_mode}" == "1" ]]; then
  : "${QWEN_EXO_PYTHON:?QWEN_EXO_PYTHON is required for native execution}"
  if [[ ! -x "${QWEN_EXO_PYTHON}" ]]; then
    echo "Native Python executable not found or not executable: ${QWEN_EXO_PYTHON}" >&2
    exit 1
  fi
  export PATH="$(dirname -- "${QWEN_EXO_PYTHON}"):${PATH:-}"
  export PYTHONPATH="${QWEN_EXO_SOURCE_PATH}/python${PYTHONPATH:+:${PYTHONPATH}}"
fi
# Capacity defaults match the verified single-PRO6000 reference. Saved managed
# settings take precedence; these defaults do not migrate an existing service.
: "${QWEN_EXO_CONTEXT_LENGTH:=262144}"
: "${QWEN_EXO_TP_SIZE:=1}"
: "${QWEN_EXO_DOCKER_GPUS:=all}"
: "${QWEN_EXO_DTYPE:=bfloat16}"
# The shared service launcher applies quantization, resident Marlin experts and
# exact EAGLE 3/1/4 together only for the selected MAIN model's SM120 marker.
# Do not enable part of that numerical profile through shell defaults.
: "${QWEN_EXO_QUANTIZATION:=}"
: "${QWEN_EXO_KV_CACHE_DTYPE:=fp8_e4m3}"
: "${QWEN_EXO_EXPERIMENTAL_ACTIVATION_TRAINING:=0}"
: "${QWEN_EXO_ENGRAM_PATH:=}"
: "${QWEN_EXO_SPECULATIVE_ALGORITHM:=}"
: "${QWEN_EXO_SPECULATIVE_DRAFT_MODEL_PATH:=}"
: "${QWEN_EXO_SPECULATIVE_DRAFT_MODEL_REVISION:=main}"
: "${QWEN_EXO_SPECULATIVE_NUM_STEPS:=}"
: "${QWEN_EXO_SPECULATIVE_EAGLE_TOPK:=}"
: "${QWEN_EXO_SPECULATIVE_NUM_DRAFT_TOKENS:=}"
: "${QWEN_EXO_SPECULATIVE_TOKEN_MAP:=}"
# "decode" routes target verify to the decode backend (needed for NVFP4 KV,
# whose FlashInfer prefill path would dequantize every context per step).
: "${QWEN_EXO_SPECULATIVE_ATTENTION_MODE:=}"
: "${QWEN_EXO_SPECULATIVE_DRAFT_WINDOW_SIZE:=}"
: "${QWEN_EXO_SPECULATIVE_DRAFT_MODEL_QUANTIZATION:=}"
: "${QWEN_EXO_SPECULATIVE_MOE_RUNNER_BACKEND:=}"
: "${QWEN_EXO_SPECULATIVE_USE_REJECTION_SAMPLING:=0}"
: "${QWEN_EXO_SPECULATIVE_ACCEPT_THRESHOLD_SINGLE:=}"
: "${QWEN_EXO_SPECULATIVE_ACCEPT_THRESHOLD_ACC:=}"
# Experimental only: keep relaxed acceptance disabled unless explicitly benchmarked.
: "${QWEN_EXO_DFLASH_THINK_ACCEPT_MODE:=off}"
: "${QWEN_EXO_DFLASH_THINK_ACCEPT_PROBABILITY:=0.60}"
: "${QWEN_EXO_SERVICE_CONFIG_PATH:=/data/qwen-exo/service-config.json}"
if [[ -n "${QWEN_EXO_QUANTIZATION}" ]]; then
  QWEN_EXO_QUANTIZATION_LABEL="${QWEN_EXO_QUANTIZATION}"
else
  QWEN_EXO_QUANTIZATION_LABEL=unquant
fi
: "${QWEN_EXO_STATE_DIRECTORY_NAME:=state-cuda-tp${QWEN_EXO_TP_SIZE}-${QWEN_EXO_QUANTIZATION_LABEL}-${QWEN_EXO_KV_CACHE_DTYPE}}"
: "${QWEN_EXO_USE_JIT_FP8_QUANT:=1}"
: "${QWEN_EXO_LOGPROB_CHUNK_SIZE:=512}"
: "${QWEN_EXO_MEM_FRACTION_STATIC:=0.95}"
: "${QWEN_EXO_MAX_RUNNING_REQUESTS:=10}"
: "${QWEN_EXO_MAX_TOTAL_TOKENS:=1300032}"
: "${QWEN_EXO_CPU_OFFLOAD_GB:=0}"
# Optional isolated Qwen4 native PLE and expert paging. These never change
# num_experts_per_tok: all checkpoint-selected experts still execute.
: "${QWEN_EXO_NATIVE_PLE_DISK_PATH:=}"
: "${QWEN_EXO_NATIVE_PLE_BACKEND:=mmap}"
: "${QWEN_EXO_HOST_KV_CACHE:=1}"
: "${QWEN_EXO_CPU_EXPERT_PAGING:=0}"
: "${QWEN_EXO_MOE_RUNNER_BACKEND:=}"
# Cover the default ten-request capacity without unbounded graph expansion.
: "${QWEN_EXO_CUDA_GRAPH_MAX_BS:=10}"
: "${QWEN_EXO_CUDA_GRAPH_BS_DECODE:=}"
: "${QWEN_EXO_CUDA_GRAPH_BACKEND_DECODE:=full}"
: "${QWEN_EXO_CUDA_GRAPH_BACKEND_PREFILL:=disabled}"
: "${QWEN_EXO_QWEN4_EXPERIMENTAL_BREAKABLE_PREFILL:=0}"
: "${QWEN_EXO_QWEN4_RK_LOOP:=0}"
: "${QWEN_EXO_QWEN4_RK_LOOP_STEPS:=2}"
: "${QWEN_EXO_CUDA_GRAPH_BS_PREFILL:=128 256 512 1024}"
if [[ "${QWEN_EXO_CPU_EXPERT_PAGING}" == "1" ]]; then
  # CPU expert transfers remain eager-only. Disk PLE is staged before full
  # decode graph replay and therefore does not require disabling that graph.
  QWEN_EXO_CUDA_GRAPH_BACKEND_DECODE=disabled
  QWEN_EXO_CUDA_GRAPH_BACKEND_PREFILL=disabled
fi
: "${QWEN_EXO_PORT:=30000}"
: "${QWEN_EXO_MAX_INTERNAL_FANOUT:=32}"
: "${QWEN_EXO_MAX_INTERNAL_TOKENS:=12288}"
: "${QWEN_EXO_MAX_PREFILL_TOKENS:=32768}"
: "${QWEN_EXO_CHUNKED_PREFILL_SIZE:=1024}"
: "${QWEN_EXO_MAX_OUTPUT_TOKENS:=32768}"
: "${QWEN_EXO_MAX_REASONING_TOKENS:=8192}"
: "${QWEN_EXO_REASONING_BUDGET_MIN:=8192}"
: "${QWEN_EXO_REASONING_BUDGET_LOW:=8192}"
: "${QWEN_EXO_REASONING_BUDGET_MEDIUM:=8192}"
: "${QWEN_EXO_REASONING_BUDGET_HIGH:=8192}"
: "${QWEN_EXO_REASONING_BUDGET_XHIGH:=8192}"
: "${QWEN_EXO_THINK_SUPPRESS_AFTER_TOKENS:=512}"
: "${QWEN_EXO_THINK_SUPPRESS_STRENGTH:=5}"
: "${QWEN_EXO_THINK_LANDING_START_RATIO:=0.75}"
: "${QWEN_EXO_THINK_LANDING_BIAS:=8}"
: "${QWEN_EXO_REASONING_MODE:=fixed}"
: "${QWEN_EXO_FORCE_AUTO_REASONING:=0}"
: "${QWEN_EXO_REASONING_SESSION_ONCE:=0}"
: "${QWEN_EXO_REASONING_DYNAMIC_CONTEXT_TOKENS:=2048}"
: "${QWEN_EXO_MAMBA_STRATEGY:=extra_buffer}"
# GDN state pool size relative to the full-attention KV pool (sglang default 0.9),
# or an explicit slot count; with speculative decoding an explicit count also
# reserves the per-draft-token intermediate states before sizing the KV pool.
: "${QWEN_EXO_MAMBA_FULL_MEMORY_RATIO:=}"
: "${QWEN_EXO_MAX_MAMBA_CACHE_SIZE:=64}"
: "${QWEN_EXO_MAMBA_SSM_DTYPE:=bfloat16}"

: "${QWEN_EXO_OBSERVER_MODE:=off}"
: "${QWEN_EXO_ENABLE_HYBRID_PREFIX:=1}"
: "${QWEN_EXO_ENABLE_POLICY_DATA:=1}"
: "${QWEN_EXO_ENABLE_CAPSULE:=0}"
: "${QWEN_EXO_Q_DRIFT_THRESHOLD:=0.35}"
: "${QWEN_EXO_MOE_TOP_K:=}"
: "${QWEN_EXO_MOE_EXTRA_EXPERTS:=0}"
: "${QWEN_EXO_ENABLE_RETURN_ROUTED_EXPERTS:=0}"
: "${QWEN_EXO_CONSOLE_TRACE_DEFAULT_SCOPE:=activity}"
: "${QWEN_EXO_REFLECTION_MEMORY_MODE:=off}"
: "${QWEN_EXO_REFLECTION_MEMORY_IDLE_SECONDS:=600}"
: "${QWEN_EXO_REFLECTION_MEMORY_MIN_EVENTS:=3}"
: "${QWEN_EXO_REFLECTION_MEMORY_MIN_TOKENS:=256}"
: "${QWEN_EXO_REFLECTION_MEMORY_MAX_ATTEMPTS:=3}"
: "${QWEN_EXO_REFLECTION_MEMORY_MAX_OUTPUT_TOKENS:=4096}"
: "${QWEN_EXO_REFLECTION_MEMORY_MAX_HISTORY_TOKENS:=92160}"
: "${QWEN_EXO_RESPONSE_COMPACTION_MODE:=off}"
: "${QWEN_EXO_WORKSPACE_SAFETY_RESERVE_MIB:=512}"
: "${QWEN_EXO_TELEMETRY_INCLUDE_TEXT:=0}"
: "${QWEN_EXO_SCORE_BIAS_MODE:=off}"
: "${QWEN_EXO_SCORE_BIAS_MIN_SURPRISAL:=0.8}"
: "${QWEN_EXO_SCORE_BIAS_MAX:=0.25}"
: "${QWEN_EXO_SCORE_BIAS_HALF_LIFE_STEPS:=4.0}"
: "${QWEN_EXO_SCORE_BIAS_MAX_BLOCKS:=8}"
: "${QWEN_EXO_SCORE_BIAS_MIN_AGE_STEPS:=2}"
: "${QWEN_EXO_SCORE_BIAS_MAX_AGE_STEPS:=16}"
: "${QWEN_EXO_SCORE_BIAS_TAIL_TOKENS:=4096}"
: "${QWEN_EXO_SCORE_BIAS_TAIL_RATIO:=0.15}"
: "${QWEN_EXO_SCORE_BIAS_SELECTED_BLOCKS:=2}"
# Full attention runs on FlashInfer: FA3/FA4 ship no SM120 kernels. CUDA Score
# Bias edits scores inside the Triton attention kernel, so it keeps Triton.
# NVFP4 KV splits the phases: FlashInfer prefill reads a dequant workspace and
# trtllm_mha (XQA) decode reads the packed FP4 cache.
if [[ "${QWEN_EXO_SCORE_BIAS_MODE}" == "off" ]]; then
  : "${QWEN_EXO_ATTENTION_BACKEND:=flashinfer}"
else
  : "${QWEN_EXO_ATTENTION_BACKEND:=triton}"
fi
: "${QWEN_EXO_PREFILL_ATTENTION_BACKEND:=}"
: "${QWEN_EXO_DECODE_ATTENTION_BACKEND:=}"
: "${QWEN_EXO_SAMPLING_BACKEND:=flashinfer}"
: "${SGLANG_ENABLE_REQUEST_DECOMPRESSION:=1}"
# Keep JSON defaults out of ${...} expansion: embedded braces terminate it.
if [[ -z "${QWEN_EXO_MM_PROCESS_CONFIG:-}" ]]; then
  QWEN_EXO_MM_PROCESS_CONFIG='{"image":{"device":"cpu"}}'
fi
if [[ -z "${QWEN_EXO_DEFAULT_CHAT_TEMPLATE_KWARGS:-}" ]]; then
  QWEN_EXO_DEFAULT_CHAT_TEMPLATE_KWARGS='{"enable_thinking":true,"preserve_thinking":true}'
fi

case "${QWEN_EXO_ENABLED}" in
  0|1) ;;
  *)
    echo "Invalid QWEN_EXO_ENABLED=${QWEN_EXO_ENABLED@Q}; expected 0 or 1." >&2
    exit 1
    ;;
esac
case "${QWEN_EXO_CPU_EXPERT_PAGING}" in
  0|1) ;;
  *)
    echo "Invalid QWEN_EXO_CPU_EXPERT_PAGING; expected 0 or 1." >&2
    exit 1
    ;;
esac
if [[ -n "${QWEN_EXO_NATIVE_PLE_DISK_PATH}" ]]; then
  if [[ ! -d "${QWEN_EXO_NATIVE_PLE_DISK_PATH}" ]]; then
    echo "Native PLE checkpoint directory not found: ${QWEN_EXO_NATIVE_PLE_DISK_PATH}" >&2
    exit 1
  fi
  case "${QWEN_EXO_NATIVE_PLE_BACKEND}" in
    pread|mmap) ;;
    *)
      echo "Native PLE backend must be pread or mmap." >&2
      exit 1
      ;;
  esac
fi

if [[ -z "${QWEN_EXO_MODEL_PATH:-}" ]]; then
  echo "QWEN_EXO_MODEL_PATH is required; set it to a local checkpoint directory." >&2
  exit 1
fi
if [[ -z "${QWEN_EXO_DATA_PATH:-}" ]]; then
  echo "QWEN_EXO_DATA_PATH is required; set it to a persistent runtime directory." >&2
  exit 1
fi
if [[ ! -d "${QWEN_EXO_MODEL_PATH}" ]]; then
  echo "Model directory not found: ${QWEN_EXO_MODEL_PATH}" >&2
  exit 1
fi
QWEN_EXO_MODEL_CATALOG_PATH="${QWEN_EXO_MODEL_CATALOG_PATH:-$(dirname -- "${QWEN_EXO_MODEL_PATH}")}"
if [[ ! -d "${QWEN_EXO_MODEL_CATALOG_PATH}" ]]; then
  echo "Model catalog directory not found: ${QWEN_EXO_MODEL_CATALOG_PATH}" >&2
  exit 1
fi
catalog_host_roots=("${QWEN_EXO_MODEL_CATALOG_PATH}")
if [[ -n "${QWEN_EXO_MODEL_CATALOG_EXTRA_PATHS:-}" ]]; then
  IFS=':' read -r -a extra_catalog_roots <<< "${QWEN_EXO_MODEL_CATALOG_EXTRA_PATHS}"
  for root in "${extra_catalog_roots[@]}"; do
    [[ -z "${root}" ]] && continue
    if [[ ! -d "${root}" ]]; then
      echo "Additional model catalog directory not found: ${root}" >&2
      exit 1
    fi
    catalog_host_roots+=("${root}")
  done
fi
catalog_container_roots=()
for index in "${!catalog_host_roots[@]}"; do
  catalog_container_roots+=("/models/catalog-${index}")
done
QWEN_EXO_MODEL_CATALOG_ROOTS="$(IFS=:; echo "${catalog_container_roots[*]}")"
: "${QWEN_EXO_MODEL_CATALOG_CONFIG:=/data/qwen-exo/model-catalog.json}"
: "${QWEN_EXO_MODEL_DATA_ROOT:=/data/qwen-exo}"
: "${QWEN_EXO_PRE_COMPLETE_PATH:=${QWEN_EXO_DATA_PATH}/pre-complete}"

native_translate_path() {
  local value="$1"
  local index container_root suffix
  for index in "${!catalog_container_roots[@]}"; do
    container_root="${catalog_container_roots[index]}"
    case "${value}" in
      "${container_root}")
        printf '%s' "${catalog_host_roots[index]}"
        return
        ;;
      "${container_root}"/*)
        suffix="${value#"${container_root}"}"
        printf '%s%s' "${catalog_host_roots[index]}" "${suffix}"
        return
        ;;
    esac
  done
  case "${value}" in
    /data/qwen-exo-pre-complete)
      printf '%s' "${QWEN_EXO_PRE_COMPLETE_PATH}"
      ;;
    /data/qwen-exo-pre-complete/*)
      printf '%s%s' "${QWEN_EXO_PRE_COMPLETE_PATH}" "${value#/data/qwen-exo-pre-complete}"
      ;;
    /data/qwen-exo)
      printf '%s' "${QWEN_EXO_DATA_PATH}"
      ;;
    /data/qwen-exo/*)
      printf '%s%s' "${QWEN_EXO_DATA_PATH}" "${value#/data/qwen-exo}"
      ;;
    *)
      printf '%s' "${value}"
      ;;
  esac
}

if [[ "${native_mode}" == "1" ]]; then
  QWEN_EXO_MODEL_CATALOG_ROOTS="$(IFS=:; echo "${catalog_host_roots[*]}")"
  QWEN_EXO_MODEL_CATALOG_CONFIG="$(native_translate_path "${QWEN_EXO_MODEL_CATALOG_CONFIG}")"
  QWEN_EXO_MODEL_DATA_ROOT="${QWEN_EXO_DATA_PATH}"
fi
export QWEN_EXO_MODEL_PATH QWEN_EXO_MODEL_CATALOG_PATH QWEN_EXO_DATA_PATH
export QWEN_EXO_MODEL_CATALOG_ROOTS QWEN_EXO_MODEL_CATALOG_CONFIG QWEN_EXO_MODEL_DATA_ROOT
export QWEN_EXO_PRE_COMPLETE_PATH

if [[ ! -f "${QWEN_EXO_SOURCE_PATH}/python/sglang/srt/server_args.py" ]]; then
  echo "QWEN-EXO source tree not found: ${QWEN_EXO_SOURCE_PATH}" >&2
  exit 1
fi

if [[ "${QWEN_EXO_ENABLED}" == "1" ]]; then
  if ! model_variant="$("${QWEN_EXO_PYTHON:-python3}" \
    "${QWEN_EXO_SOURCE_PATH}/python/qwen_exo_booster/fingerprint.py" \
    --print-variant "${QWEN_EXO_MODEL_PATH}")"; then
    echo "QWEN-EXO startup aborted before GPU admission." >&2
    exit 2
  fi
  echo "QWEN-EXO model accepted: ${model_variant} (${QWEN_EXO_MODEL_PATH})"
  if [[ "${model_variant}" == "qwen4-exp-flash-next" ]]; then
    if [[ -n "${QWEN_EXO_ENGRAM_PATH:-}" ]]; then
      echo "Qwen4 GR is incompatible with the old external Engram reader; unset QWEN_EXO_ENGRAM_PATH." >&2
      exit 2
    fi
    if [[ "${QWEN_EXO_SCORE_BIAS_MODE}" != "off" ]]; then
      echo "Qwen4 QSA does not implement dense Score Bias; set QWEN_EXO_SCORE_BIAS_MODE=off." >&2
      exit 2
    fi
  fi
fi

active_pids="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | sed '/^$/d' | sort -u)"
if [[ -n "${active_pids}" ]]; then
  echo "Refusing to start while GPU compute PIDs are active: ${active_pids}" >&2
  exit 1
fi

# Seed only reviewed precompile sources. Existing canonical files are refreshed,
# while unrelated user uploads and nested directories remain untouched. Compiled
# Tensor Bank and Native Bank artifacts are always generated in the runtime data
# root and are never copied from the repository.
seed_corpus() {
  local source_directory="$1"
  local target_directory="$2"
  if [[ -d "${source_directory}" ]]; then
    mkdir -p "${target_directory}"
    cp -a "${source_directory}/." "${target_directory}/"
  fi
}

mkdir -p \
  "${QWEN_EXO_DATA_PATH}/knowledge" \
  "${QWEN_EXO_DATA_PATH}/policydata" \
  "${QWEN_EXO_DATA_PATH}/cognition" \
  "${QWEN_EXO_DATA_PATH}/${QWEN_EXO_STATE_DIRECTORY_NAME}" \
  "${QWEN_EXO_PRE_COMPLETE_PATH}" \
  "${QWEN_EXO_DATA_PATH}/logs"
seed_corpus \
  "${QWEN_EXO_SOURCE_PATH}/scripts/qwen_exo/corpus/knowledge" \
  "${QWEN_EXO_DATA_PATH}/knowledge"
# PolicyData is operator-managed and must remain a single document. Seed it only
# when the persistent lane is empty; never overwrite legitimate operator edits.
# Recover the exact validation fixture left by smoke_contracts.py before that
# smoke became non-mutating. This hash guard cannot match a real policy document.
policy_target="${QWEN_EXO_DATA_PATH}/policydata/coding-agent-execution-policy.md"
legacy_smoke_policy_sha256="888f47d2e3206c0c7bee46bfb403ed81a73a002c08c18fbf3ef34fdfa763b5e4"
if [[ -f "${policy_target}" ]] && \
   [[ "$(sha256sum "${policy_target}" | cut -d ' ' -f 1)" == "${legacy_smoke_policy_sha256}" ]]; then
  echo "Restoring authoritative PolicyData over a stale validation fixture."
  install -m 0644 \
    "${QWEN_EXO_SOURCE_PATH}/scripts/qwen_exo/corpus/policydata/coding-agent-execution-policy.md" \
    "${policy_target}"
fi
if ! find "${QWEN_EXO_DATA_PATH}/policydata" -maxdepth 1 -type f \( -name '*.md' -o -name '*.markdown' \) -print -quit | grep -q .; then
  install -m 0644 \
    "${QWEN_EXO_SOURCE_PATH}/scripts/qwen_exo/corpus/policydata/coding-agent-execution-policy.md" \
    "${policy_target}"
fi
seed_corpus \
  "${QWEN_EXO_SOURCE_PATH}/scripts/qwen_exo/corpus/cognition" \
  "${QWEN_EXO_DATA_PATH}/cognition"


if [[ "${native_mode}" == "1" ]]; then
  runtime_service_config="$(native_translate_path "${QWEN_EXO_SERVICE_CONFIG_PATH}")"
  runtime_api_key_store="${QWEN_EXO_DATA_PATH}/api-keys.json"
  runtime_pre_complete="${QWEN_EXO_PRE_COMPLETE_PATH}"
else
  runtime_service_config="${QWEN_EXO_SERVICE_CONFIG_PATH}"
  runtime_api_key_store=/data/qwen-exo/api-keys.json
  runtime_pre_complete=/data/qwen-exo-pre-complete
fi
runtime_env=(
  NCCL_P2P_DISABLE=1
  NCCL_SHM_DISABLE=0
  "SGLANG_ENABLE_REQUEST_DECOMPRESSION=${SGLANG_ENABLE_REQUEST_DECOMPRESSION}"
  "SGLANG_MAMBA_SSM_DTYPE=${QWEN_EXO_MAMBA_SSM_DTYPE}"
  "SGLANG_MAMBA_CONV_DTYPE=${QWEN_EXO_MAMBA_SSM_DTYPE}"
  "SGLANG_OPT_USE_JIT_PER_TOKEN_GROUP_QUANT=${QWEN_EXO_USE_JIT_FP8_QUANT}"
  "SGLANG_LOGPROB_CHUNK_SIZE=${QWEN_EXO_LOGPROB_CHUNK_SIZE}"
  "SGLANG_QWEN_EXO_WORKSPACE_SAFETY_RESERVE_MIB=${QWEN_EXO_WORKSPACE_SAFETY_RESERVE_MIB}"
  "SGLANG_DFLASH_DISABLE_TORCH_COMPILE=${SGLANG_DFLASH_DISABLE_TORCH_COMPILE:-0}"
  "QWEN_EXO_SERVICE_CONFIG=${runtime_service_config}"
  "QWEN_EXO_API_KEY_STORE=${runtime_api_key_store}"
  QWEN_EXO_MANAGED_RESTART=1
  "QWEN_EXO_EXPERIMENTAL_ACTIVATION_TRAINING=${QWEN_EXO_EXPERIMENTAL_ACTIVATION_TRAINING:-0}"
  "QWEN_EXO_DEFAULT_ACTIVATION_EDITOR=${QWEN_EXO_DEFAULT_ACTIVATION_EDITOR:-}"
  "QWEN_EXO_DEFAULT_ACTIVATION_EDITOR_STRENGTH=${QWEN_EXO_DEFAULT_ACTIVATION_EDITOR_STRENGTH:-}"
  "QWEN_EXO_MODEL_CATALOG_ROOTS=${QWEN_EXO_MODEL_CATALOG_ROOTS}"
  "QWEN_EXO_MODEL_CATALOG_CONFIG=${QWEN_EXO_MODEL_CATALOG_CONFIG}"
  "QWEN_EXO_MODEL_DATA_ROOT=${QWEN_EXO_MODEL_DATA_ROOT}"
  "QWEN_EXO_PRE_COMPLETE_KNOWLEDGE_DIR=${runtime_pre_complete}"
)
for debug_env in \
  CUDA_LAUNCH_BLOCKING \
  NCCL_DEBUG \
  NCCL_DEBUG_SUBSYS \
  SGLANG_KERNEL_API_LOGLEVEL \
  SGLANG_KERNEL_API_LOGDEST \
  SGLANG_KERNEL_API_DUMP_DIR \
  SGLANG_KERNEL_API_DUMP_INCLUDE \
  SGLANG_KERNEL_API_DUMP_EXCLUDE; do
  if [[ -n "${!debug_env:-}" ]]; then
    runtime_env+=( "${debug_env}=${!debug_env}" )
  fi
done
unset debug_env
# SM121 (DGX Spark / GB10) execution candidates are read from the process
# environment; pass explicit values through into docker containers too.
for sm121_env in \
  QWEN_EXO_SM121_KERNEL_CANDIDATES \
  QWEN_EXO_SM121_PERSISTENT_MOE \
  QWEN_EXO_SM121_JOINT_A_PREFILL \
  QWEN_EXO_SM121_DRAFT_INT8 \
  QWEN_EXO_ROUTED_FINISH_FUSION \
  QWEN_EXO_NATIVE_ROUTED_INPUT_REUSE \
  QWEN_EXO_NATIVE_ROUTED_TENSORCORE \
  QWEN_EXO_NATIVE_ROUTED_GROUPED_GEMM; do
  if [[ -n "${!sm121_env:-}" ]]; then
    runtime_env+=( "${sm121_env}=${!sm121_env}" )
  fi
done
unset sm121_env

if [[ "${native_mode}" == "0" ]]; then
  docker rm -f "${QWEN_EXO_CONTAINER}" >/dev/null 2>&1 || true
fi

docker_args=(
  --restart unless-stopped
  --name "${QWEN_EXO_CONTAINER}"
  --gpus "${QWEN_EXO_DOCKER_GPUS}"
  --ipc=host
  --network=host
  --ulimit memlock=-1
  -v "${QWEN_EXO_DATA_PATH}:/data/qwen-exo"
  -v "${QWEN_EXO_PRE_COMPLETE_PATH}:/data/qwen-exo-pre-complete"
  -v "${QWEN_EXO_SOURCE_PATH}/python:/sgl-workspace/sglang/python:ro"
)
if [[ -n "${QWEN_EXO_NATIVE_PLE_DISK_PATH}" ]]; then
  docker_args+=( -v "${QWEN_EXO_NATIVE_PLE_DISK_PATH}:/models/native-ple:ro" )
fi
for environment in "${runtime_env[@]}"; do
  docker_args+=( -e "${environment}" )
done
unset environment
for index in "${!catalog_host_roots[@]}"; do
  docker_args+=( -v "${catalog_host_roots[index]}:${catalog_container_roots[index]}:ro" )
done



server_args=(
  --model-path "${catalog_container_roots[0]}/$(basename -- "${QWEN_EXO_MODEL_PATH}")"
  --served-model-name "${QWEN_EXO_SERVED_MODEL_NAME}"
  --tp-size "${QWEN_EXO_TP_SIZE}"
  --dtype "${QWEN_EXO_DTYPE}"
  --kv-cache-dtype "${QWEN_EXO_KV_CACHE_DTYPE}"
  --qwen4-ple-backend "${QWEN_EXO_NATIVE_PLE_BACKEND}"
  --context-length "${QWEN_EXO_CONTEXT_LENGTH}"
  --mem-fraction-static "${QWEN_EXO_MEM_FRACTION_STATIC}"
  --max-running-requests "${QWEN_EXO_MAX_RUNNING_REQUESTS}"
  --max-prefill-tokens "${QWEN_EXO_MAX_PREFILL_TOKENS}"
  --attention-backend "${QWEN_EXO_ATTENTION_BACKEND}"
  --sampling-backend "${QWEN_EXO_SAMPLING_BACKEND}"
  --disable-custom-all-reduce
  --cuda-graph-backend-decode "${QWEN_EXO_CUDA_GRAPH_BACKEND_DECODE}"
  --cuda-graph-backend-prefill "${QWEN_EXO_CUDA_GRAPH_BACKEND_PREFILL}"
  --cuda-graph-max-bs-decode "${QWEN_EXO_CUDA_GRAPH_MAX_BS}"
  # Internal QWEN-EXO jobs use negative priorities; keep ordinary user requests
  # at zero so control-plane work is not ordered behind the implicit min-int default.
  --default-priority-value 0
  --enable-priority-scheduling
  --mamba-radix-cache-strategy "${QWEN_EXO_MAMBA_STRATEGY}"
  --page-size 64
  --reasoning-parser qwen3
  --tool-call-parser qwen3_coder
  --default-chat-template-kwargs
  "${QWEN_EXO_DEFAULT_CHAT_TEMPLATE_KWARGS}"
  --watchdog-timeout 1200
  --host "${QWEN_EXO_HOST}"
  --port "${QWEN_EXO_PORT}"
)
# Exact small-batch buckets avoid padding nine EAGLE requests to ten (36 versus
# 40 target-verification rows). Wider deployments retain SGLang's sparse policy.
if [[ -n "${QWEN_EXO_CUDA_GRAPH_BS_DECODE}" ]]; then
  if [[ ! "${QWEN_EXO_CUDA_GRAPH_BS_DECODE}" =~ ^[1-9][0-9]*([[:blank:]]+[1-9][0-9]*)*$ ]]; then
    echo "QWEN_EXO_CUDA_GRAPH_BS_DECODE must be a space-separated list of positive integers." >&2
    exit 1
  fi
  read -r -a decode_graph_buckets <<< "${QWEN_EXO_CUDA_GRAPH_BS_DECODE}"
  server_args+=( --cuda-graph-bs-decode "${decode_graph_buckets[@]}" )
  unset decode_graph_buckets
elif [[ "${QWEN_EXO_CUDA_GRAPH_MAX_BS}" =~ ^([1-9]|10)$ ]]; then
  decode_graph_buckets=()
  for ((batch_size=1; batch_size<=QWEN_EXO_CUDA_GRAPH_MAX_BS; batch_size++)); do
    decode_graph_buckets+=( "${batch_size}" )
  done
  server_args+=( --cuda-graph-bs-decode "${decode_graph_buckets[@]}" )
  unset decode_graph_buckets batch_size
fi

case "${QWEN_EXO_QWEN4_RK_LOOP_STEPS}" in
  2|4|6) ;;
  *) echo "QWEN_EXO_QWEN4_RK_LOOP_STEPS must be 2, 4 or 6." >&2; exit 1 ;;
esac
case "${QWEN_EXO_QWEN4_RK_LOOP}" in
  0) ;;
  1) server_args+=( --qwen4-rk-loop --qwen4-rk-loop-steps "${QWEN_EXO_QWEN4_RK_LOOP_STEPS}" ) ;;
  *)
    echo "QWEN_EXO_QWEN4_RK_LOOP must be 0 or 1." >&2
    exit 1
    ;;
esac

case "${QWEN_EXO_QWEN4_EXPERIMENTAL_BREAKABLE_PREFILL}" in
  0) ;;
  1)
    if [[ "${QWEN_EXO_CUDA_GRAPH_BACKEND_PREFILL}" != "breakable" ]]; then
      echo "Experimental Qwen4 prefill requires QWEN_EXO_CUDA_GRAPH_BACKEND_PREFILL=breakable." >&2
      exit 1
    fi
    if [[ ! "${QWEN_EXO_CUDA_GRAPH_BS_PREFILL}" =~ ^[1-9][0-9]*([[:blank:]]+[1-9][0-9]*)*$ ]]; then
      echo "QWEN_EXO_CUDA_GRAPH_BS_PREFILL must be a space-separated list of positive integers." >&2
      exit 1
    fi
    read -r -a prefill_graph_buckets <<< "${QWEN_EXO_CUDA_GRAPH_BS_PREFILL}"
    server_args+=( --qwen4-experimental-breakable-prefill --cuda-graph-bs-prefill "${prefill_graph_buckets[@]}" )
    unset prefill_graph_buckets
    ;;
  *)
    echo "QWEN_EXO_QWEN4_EXPERIMENTAL_BREAKABLE_PREFILL must be 0 or 1." >&2
    exit 1
    ;;
esac
if [[ -n "${QWEN_EXO_MM_PROCESS_CONFIG:-}" ]]; then
  server_args+=( --mm-process-config "${QWEN_EXO_MM_PROCESS_CONFIG}" )
fi
if [[ -n "${QWEN_EXO_NATIVE_PLE_DISK_PATH}" ]]; then
  if [[ "${native_mode}" == "1" ]]; then
    runtime_ple_disk_path="${QWEN_EXO_NATIVE_PLE_DISK_PATH}"
  else
    runtime_ple_disk_path=/models/native-ple
  fi
  server_args+=(
    --qwen4-ple-disk-path "${runtime_ple_disk_path}"
  )
fi
if [[ "${QWEN_EXO_CPU_EXPERT_PAGING}" == "1" ]]; then
  server_args+=(
    --qwen-exo-moe-cpu-offload
    --moe-runner-backend flashinfer_cutlass
    --disable-shared-experts-fusion
  )
fi
if [[ "${QWEN_EXO_CPU_EXPERT_PAGING}" != "1" && -n "${QWEN_EXO_MOE_RUNNER_BACKEND}" ]]; then
  server_args+=( --moe-runner-backend "${QWEN_EXO_MOE_RUNNER_BACKEND}" --disable-shared-experts-fusion )
fi
if [[ "${QWEN_EXO_HOST_KV_CACHE}" == "1" ]]; then
  server_args+=( --qwen4-host-kv-cache )
fi
if [[ -n "${QWEN_EXO_MAX_TOTAL_TOKENS}" ]]; then
  server_args+=( --max-total-tokens "${QWEN_EXO_MAX_TOTAL_TOKENS}" )
fi
if [[ -n "${QWEN_EXO_CHUNKED_PREFILL_SIZE}" ]]; then
  server_args+=( --chunked-prefill-size "${QWEN_EXO_CHUNKED_PREFILL_SIZE}" )
fi
if [[ -n "${QWEN_EXO_PREFILL_ATTENTION_BACKEND}" ]]; then
  server_args+=( --prefill-attention-backend "${QWEN_EXO_PREFILL_ATTENTION_BACKEND}" )
fi
if [[ -n "${QWEN_EXO_DECODE_ATTENTION_BACKEND}" ]]; then
  server_args+=( --decode-attention-backend "${QWEN_EXO_DECODE_ATTENTION_BACKEND}" )
fi
if [[ -n "${QWEN_EXO_MAMBA_FULL_MEMORY_RATIO}" ]]; then
  server_args+=( --mamba-full-memory-ratio "${QWEN_EXO_MAMBA_FULL_MEMORY_RATIO}" )
fi
if [[ -n "${QWEN_EXO_MAX_MAMBA_CACHE_SIZE}" ]]; then
  server_args+=( --max-mamba-cache-size "${QWEN_EXO_MAX_MAMBA_CACHE_SIZE}" )
fi
if [[ -n "${QWEN_EXO_SPECULATIVE_ALGORITHM}" ]]; then
  server_args+=( --speculative-algorithm "${QWEN_EXO_SPECULATIVE_ALGORITHM}" )
  if [[ -n "${QWEN_EXO_SPECULATIVE_DRAFT_MODEL_PATH}" ]]; then
    server_args+=( --speculative-draft-model-path "${QWEN_EXO_SPECULATIVE_DRAFT_MODEL_PATH}" )
  fi
  if [[ -n "${QWEN_EXO_SPECULATIVE_DRAFT_MODEL_REVISION}" ]]; then
    server_args+=( --speculative-draft-model-revision "${QWEN_EXO_SPECULATIVE_DRAFT_MODEL_REVISION}" )
  fi
  if [[ -n "${QWEN_EXO_SPECULATIVE_NUM_STEPS}" ]]; then
    server_args+=( --speculative-num-steps "${QWEN_EXO_SPECULATIVE_NUM_STEPS}" )
  fi
  if [[ -n "${QWEN_EXO_SPECULATIVE_EAGLE_TOPK}" ]]; then
    server_args+=( --speculative-eagle-topk "${QWEN_EXO_SPECULATIVE_EAGLE_TOPK}" )
  fi
  if [[ -n "${QWEN_EXO_SPECULATIVE_NUM_DRAFT_TOKENS}" ]]; then
    server_args+=( --speculative-num-draft-tokens "${QWEN_EXO_SPECULATIVE_NUM_DRAFT_TOKENS}" )
  fi
  if [[ -n "${QWEN_EXO_SPECULATIVE_TOKEN_MAP}" ]]; then
    server_args+=( --speculative-token-map "${QWEN_EXO_SPECULATIVE_TOKEN_MAP}" )
  fi
  if [[ -n "${QWEN_EXO_SPECULATIVE_ATTENTION_MODE}" ]]; then
    server_args+=( --speculative-attention-mode "${QWEN_EXO_SPECULATIVE_ATTENTION_MODE}" )
  fi
  if [[ -n "${QWEN_EXO_SPECULATIVE_DRAFT_WINDOW_SIZE}" ]]; then
    server_args+=( --speculative-draft-window-size "${QWEN_EXO_SPECULATIVE_DRAFT_WINDOW_SIZE}" )
  fi
  if [[ -n "${QWEN_EXO_SPECULATIVE_DRAFT_MODEL_QUANTIZATION}" ]]; then
    server_args+=( --speculative-draft-model-quantization "${QWEN_EXO_SPECULATIVE_DRAFT_MODEL_QUANTIZATION}" )
  fi
  if [[ -n "${QWEN_EXO_SPECULATIVE_MOE_RUNNER_BACKEND}" ]]; then
    server_args+=( --speculative-moe-runner-backend "${QWEN_EXO_SPECULATIVE_MOE_RUNNER_BACKEND}" )
  fi
  case "${QWEN_EXO_SPECULATIVE_USE_REJECTION_SAMPLING}" in
    0) ;;
    1) server_args+=( --speculative-use-rejection-sampling ) ;;
    *)
      echo "QWEN_EXO_SPECULATIVE_USE_REJECTION_SAMPLING must be 0 or 1." >&2
      exit 1
      ;;
  esac
  if [[ -n "${QWEN_EXO_SPECULATIVE_ACCEPT_THRESHOLD_SINGLE}" ]]; then
    server_args+=( --speculative-accept-threshold-single "${QWEN_EXO_SPECULATIVE_ACCEPT_THRESHOLD_SINGLE}" )
  fi
  if [[ -n "${QWEN_EXO_SPECULATIVE_ACCEPT_THRESHOLD_ACC}" ]]; then
    server_args+=( --speculative-accept-threshold-acc "${QWEN_EXO_SPECULATIVE_ACCEPT_THRESHOLD_ACC}" )
  fi
fi
if [[ "${QWEN_EXO_EXPERIMENTAL_ACTIVATION_TRAINING}" == "1" ]]; then
  server_args+=( --qwen-exo-experimental-activation-training )
fi
# Engram's 52 GB table is pinned from host files the manifest points at, so it
# runs natively only.
if [[ -n "${QWEN_EXO_ENGRAM_PATH}" ]]; then
  if [[ "${native_mode}" != "1" ]]; then
    echo "QWEN_EXO_ENGRAM_PATH requires QWEN_EXO_NATIVE=1." >&2
    exit 1
  fi
  server_args+=( --qwen-exo-engram-path "${QWEN_EXO_ENGRAM_PATH}" )
fi
if [[ -n "${QWEN_EXO_QUANTIZATION}" ]]; then
  server_args+=( --quantization "${QWEN_EXO_QUANTIZATION}" )
fi
if [[ "${QWEN_EXO_ENABLE_RETURN_ROUTED_EXPERTS}" == "1" ]]; then
  server_args+=( --enable-return-routed-experts )
fi
if [[ "${QWEN_EXO_CPU_OFFLOAD_GB}" != "0" ]]; then
  server_args+=( --cpu-offload-gb "${QWEN_EXO_CPU_OFFLOAD_GB}" )
fi
if [[ "${QWEN_EXO_ENABLED}" == "1" ]]; then
  server_args+=(
    --enable-qwen-exo
    --qwen-exo-state-dir "/data/qwen-exo/${QWEN_EXO_STATE_DIRECTORY_NAME}"
    --qwen-exo-api-key-store /data/qwen-exo/api-keys.json
    --qwen-exo-knowledge-dir /data/qwen-exo/knowledge
    --qwen-exo-policy-data-dir /data/qwen-exo/policydata
    --qwen-exo-cognition-dir /data/qwen-exo/cognition
    --qwen-exo-max-internal-fanout "${QWEN_EXO_MAX_INTERNAL_FANOUT}"
    --qwen-exo-max-internal-tokens "${QWEN_EXO_MAX_INTERNAL_TOKENS}"
    --qwen-exo-max-output-tokens "${QWEN_EXO_MAX_OUTPUT_TOKENS}"
    --qwen-exo-max-reasoning-tokens "${QWEN_EXO_MAX_REASONING_TOKENS}"
    --qwen-exo-reasoning-budget-min "${QWEN_EXO_REASONING_BUDGET_MIN}"
    --qwen-exo-reasoning-budget-low "${QWEN_EXO_REASONING_BUDGET_LOW}"
    --qwen-exo-reasoning-budget-medium "${QWEN_EXO_REASONING_BUDGET_MEDIUM}"
    --qwen-exo-reasoning-budget-high "${QWEN_EXO_REASONING_BUDGET_HIGH}"
    --qwen-exo-reasoning-budget-xhigh "${QWEN_EXO_REASONING_BUDGET_XHIGH}"
    --qwen-exo-think-suppress-after-tokens "${QWEN_EXO_THINK_SUPPRESS_AFTER_TOKENS}"
    --qwen-exo-think-suppress-strength "${QWEN_EXO_THINK_SUPPRESS_STRENGTH}"
    --qwen-exo-think-landing-start-ratio "${QWEN_EXO_THINK_LANDING_START_RATIO}"
    --qwen-exo-think-landing-bias "${QWEN_EXO_THINK_LANDING_BIAS}"
    --qwen-exo-reasoning-mode "${QWEN_EXO_REASONING_MODE}"
    --qwen-exo-reasoning-dynamic-context-tokens "${QWEN_EXO_REASONING_DYNAMIC_CONTEXT_TOKENS}"
    --qwen-exo-observer-mode "${QWEN_EXO_OBSERVER_MODE}"
    --qwen-exo-observer-q-drift-threshold "${QWEN_EXO_Q_DRIFT_THRESHOLD}"
    --qwen-exo-console-trace-default-scope "${QWEN_EXO_CONSOLE_TRACE_DEFAULT_SCOPE}"
    --qwen-exo-reflection-memory-mode "${QWEN_EXO_REFLECTION_MEMORY_MODE}"
    --qwen-exo-reflection-memory-idle-seconds "${QWEN_EXO_REFLECTION_MEMORY_IDLE_SECONDS}"
    --qwen-exo-reflection-memory-min-events "${QWEN_EXO_REFLECTION_MEMORY_MIN_EVENTS}"
    --qwen-exo-reflection-memory-min-tokens "${QWEN_EXO_REFLECTION_MEMORY_MIN_TOKENS}"
    --qwen-exo-reflection-memory-max-attempts "${QWEN_EXO_REFLECTION_MEMORY_MAX_ATTEMPTS}"
    --qwen-exo-reflection-memory-max-output-tokens "${QWEN_EXO_REFLECTION_MEMORY_MAX_OUTPUT_TOKENS}"
    --qwen-exo-reflection-memory-max-history-tokens "${QWEN_EXO_REFLECTION_MEMORY_MAX_HISTORY_TOKENS}"
    --qwen-exo-response-compaction-mode "${QWEN_EXO_RESPONSE_COMPACTION_MODE}"
    --qwen-exo-dflash-think-accept-mode "${QWEN_EXO_DFLASH_THINK_ACCEPT_MODE}"
    --qwen-exo-dflash-think-accept-probability "${QWEN_EXO_DFLASH_THINK_ACCEPT_PROBABILITY}"
  )
  for feature in HYBRID_PREFIX POLICY_DATA CAPSULE; do
    variable="QWEN_EXO_ENABLE_${feature}"
    option="${feature,,}"
    option="${option//_/-}"
    case "${!variable}" in
      1) server_args+=( "--qwen-exo-enable-${option}" ) ;;
      0) server_args+=( "--no-qwen-exo-enable-${option}" ) ;;
      *) echo "Invalid ${variable}; expected 0 or 1." >&2; exit 1 ;;
    esac
  done
  unset feature variable option
  if [[ "${QWEN_EXO_FORCE_AUTO_REASONING}" == "1" ]]; then
    server_args+=( --qwen-exo-force-auto-reasoning )
  else
    server_args+=( --no-qwen-exo-force-auto-reasoning )
  fi
  if [[ "${QWEN_EXO_REASONING_SESSION_ONCE}" == "1" ]]; then
    server_args+=( --qwen-exo-reasoning-session-once )
  else
    server_args+=( --no-qwen-exo-reasoning-session-once )
  fi
  if [[ -n "${QWEN_EXO_MOE_TOP_K}" ]]; then
    server_args+=( --qwen-exo-moe-top-k "${QWEN_EXO_MOE_TOP_K}" )
  fi
  if [[ "${QWEN_EXO_MOE_EXTRA_EXPERTS}" != "0" ]]; then
    server_args+=( --qwen-exo-moe-extra-experts "${QWEN_EXO_MOE_EXTRA_EXPERTS}" )
  fi
  if [[ "${QWEN_EXO_TELEMETRY_INCLUDE_TEXT}" == "1" ]]; then
    server_args+=( --qwen-exo-telemetry-include-text )
  fi
  server_args+=( --qwen-exo-score-bias-mode "${QWEN_EXO_SCORE_BIAS_MODE}" )
  if [[ "${QWEN_EXO_SCORE_BIAS_MODE}" != "off" ]]; then
    server_args+=(
      --qwen-exo-score-bias-min-surprisal "${QWEN_EXO_SCORE_BIAS_MIN_SURPRISAL}"
      --qwen-exo-score-bias-max "${QWEN_EXO_SCORE_BIAS_MAX}"
      --qwen-exo-score-bias-half-life-steps "${QWEN_EXO_SCORE_BIAS_HALF_LIFE_STEPS}"
      --qwen-exo-score-bias-max-blocks "${QWEN_EXO_SCORE_BIAS_MAX_BLOCKS}"
      --qwen-exo-score-bias-min-age-steps "${QWEN_EXO_SCORE_BIAS_MIN_AGE_STEPS}"
      --qwen-exo-score-bias-max-age-steps "${QWEN_EXO_SCORE_BIAS_MAX_AGE_STEPS}"
      --qwen-exo-score-bias-tail-tokens "${QWEN_EXO_SCORE_BIAS_TAIL_TOKENS}"
      --qwen-exo-score-bias-tail-ratio "${QWEN_EXO_SCORE_BIAS_TAIL_RATIO}"
      --qwen-exo-score-bias-selected-blocks "${QWEN_EXO_SCORE_BIAS_SELECTED_BLOCKS}"
    )
  fi
fi

if [[ "${native_mode}" == "1" ]]; then
  server_args+=( --disable-flashinfer-autotune )
  native_server_args=()
  for argument in "${server_args[@]}"; do
    native_server_args+=( "$(native_translate_path "${argument}")" )
  done
  for environment in "${runtime_env[@]}"; do
    export "${environment}"
  done
  unset environment
  exec "${QWEN_EXO_PYTHON}" -m qwen_exo_booster.service_launcher -- "${native_server_args[@]}"
fi

exec docker run "${docker_args[@]}" \
  "${QWEN_EXO_IMAGE}" \
  python3 -m qwen_exo_booster.service_launcher -- "${server_args[@]}"

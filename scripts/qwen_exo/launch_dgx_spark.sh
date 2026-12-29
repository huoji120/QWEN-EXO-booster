#!/usr/bin/env bash
set -euo pipefail

# QWEN-EXO Server launcher for a single NVIDIA DGX Spark (GB10, SM121).
#
# Runs the verified server entrypoint (scripts/qwen_exo/launch_js4090.sh in
# native mode) inside the aarch64 server image built by build_image.sh, with
# the SM121 numerical contract and execution candidates used by
# serve_dgx_eval.py plus the experimental RK loop (--qwen4-rk-loop).
#
# The model profile (qwen_exo_native_mid_lora, schema 1 or 2), its base
# profile, adapter and serving PLE directory are bind-mounted at their
# identical host paths so every recorded identity hash keeps matching inside
# the container.

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "${script_dir}/../.." && pwd)"

: "${QWEN_EXO_IMAGE:=qwen-exo-booster:gb10-sm121}"
: "${QWEN_EXO_CONTAINER:=qwen-exo-server}"
: "${QWEN_EXO_SOURCE_PATH:=${repo_root}}"
# Native mode requires an absolute executable path (launch_js4090.sh tests -x).
: "${QWEN_EXO_PYTHON:=/usr/bin/python3}"
: "${QWEN_EXO_MODEL_PATH:?QWEN_EXO_MODEL_PATH must name the serving model profile directory}"
: "${QWEN_EXO_DATA_PATH:?QWEN_EXO_DATA_PATH must name a persistent runtime directory}"
: "${QWEN_EXO_MODEL_CATALOG_PATH:=$(dirname -- "${QWEN_EXO_MODEL_PATH}")}"
: "${QWEN_EXO_HOST:=127.0.0.1}"
: "${QWEN_EXO_PORT:=30000}"
: "${QWEN_EXO_SERVED_MODEL_NAME:=duckgpt}"
: "${QWEN_EXO_PYTHON_EXECUTABLE:=${QWEN_EXO_PYTHON}}"

# SM121 (GB10) numerical contract, mirroring serve_dgx_eval.py: unmarked base
# plus full native LoRA profile, ModelOpt mixed weights, Marlin non-adapted
# experts, EAGLE 3/1/4 exact rejection sampling, FP8 KV, decode CUDA graphs.
# Host KV is unavailable on GB10 (no TRTLLM sparse decode on SM121).
: "${QWEN_EXO_CONTEXT_LENGTH:=262144}"
: "${QWEN_EXO_QUANTIZATION:=modelopt_mixed}"
: "${QWEN_EXO_DTYPE:=bfloat16}"
: "${QWEN_EXO_KV_CACHE_DTYPE:=fp8_e4m3}"
: "${QWEN_EXO_MEM_FRACTION_STATIC:=0.80}"
: "${QWEN_EXO_MAX_RUNNING_REQUESTS:=4}"
: "${QWEN_EXO_MAX_TOTAL_TOKENS:=262144}"
: "${QWEN_EXO_MAX_PREFILL_TOKENS:=8192}"
: "${QWEN_EXO_CHUNKED_PREFILL_SIZE:=1024}"
: "${QWEN_EXO_CUDA_GRAPH_MAX_BS:=4}"
: "${QWEN_EXO_CUDA_GRAPH_BACKEND_DECODE:=full}"
: "${QWEN_EXO_CUDA_GRAPH_BACKEND_PREFILL:=disabled}"
: "${QWEN_EXO_HOST_KV_CACHE:=0}"
: "${QWEN_EXO_MOE_RUNNER_BACKEND:=marlin}"
: "${QWEN_EXO_SPECULATIVE_ALGORITHM:=EAGLE}"
: "${QWEN_EXO_SPECULATIVE_DRAFT_MODEL_PATH:=${QWEN_EXO_MODEL_PATH}}"
: "${QWEN_EXO_SPECULATIVE_NUM_STEPS:=3}"
: "${QWEN_EXO_SPECULATIVE_EAGLE_TOPK:=1}"
: "${QWEN_EXO_SPECULATIVE_NUM_DRAFT_TOKENS:=4}"
: "${QWEN_EXO_SPECULATIVE_DRAFT_MODEL_QUANTIZATION:=modelopt_mixed}"
: "${QWEN_EXO_SPECULATIVE_MOE_RUNNER_BACKEND:=triton}"
: "${QWEN_EXO_SPECULATIVE_USE_REJECTION_SAMPLING:=1}"
: "${QWEN_EXO_SPECULATIVE_ACCEPT_THRESHOLD_SINGLE:=1.0}"
: "${QWEN_EXO_SPECULATIVE_ACCEPT_THRESHOLD_ACC:=1.0}"
# Experimental refinement: two stages by default, additional stages require opt-in.
: "${QWEN_EXO_QWEN4_RK_LOOP:=1}"
: "${QWEN_EXO_QWEN4_RK_LOOP_STEPS:=2}"
# SM121 execution candidates (the validated serve_dgx_eval.py GB10 options).
: "${QWEN_EXO_SM121_KERNEL_CANDIDATES:=1}"
: "${QWEN_EXO_SM121_JOINT_A_PREFILL:=1}"
: "${QWEN_EXO_SM121_PERSISTENT_MOE:=1}"
: "${QWEN_EXO_ROUTED_FINISH_FUSION:=1}"
: "${QWEN_EXO_NATIVE_ROUTED_GROUPED_GEMM:=1}"
# Not recommended by the GB10 measurements.
: "${QWEN_EXO_NATIVE_ROUTED_INPUT_REUSE:=0}"
: "${QWEN_EXO_NATIVE_ROUTED_TENSORCORE:=0}"

if [[ ! -d "${QWEN_EXO_MODEL_PATH}" || ! -f "${QWEN_EXO_MODEL_PATH}/config.json" ]]; then
  echo "Model profile directory not found: ${QWEN_EXO_MODEL_PATH}" >&2
  exit 1
fi
if [[ ! -d "${QWEN_EXO_MODEL_CATALOG_PATH}" ]]; then
  echo "Model catalog directory not found: ${QWEN_EXO_MODEL_CATALOG_PATH}" >&2
  exit 1
fi
if [[ ! -f "${QWEN_EXO_SOURCE_PATH}/scripts/qwen_exo/launch_js4090.sh" ]]; then
  echo "QWEN-EXO source tree not found: ${QWEN_EXO_SOURCE_PATH}" >&2
  exit 1
fi

# A schema-2 native LoRA profile binds an explicit serving PLE directory.
if [[ -z "${QWEN_EXO_NATIVE_PLE_DISK_PATH:-}" ]]; then
  QWEN_EXO_NATIVE_PLE_DISK_PATH="$(python3 -c '
import json, sys
from pathlib import Path
config = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
adapter = config.get("qwen_exo_native_mid_lora")
serving = adapter.get("serving_ple") if isinstance(adapter, dict) else None
if (isinstance(adapter, dict) and adapter.get("schema") == 2
        and isinstance(serving, dict)
        and serving.get("backend") == "nvidia_fp8_global_scale"):
    print(Path(serving["model_path"]).resolve(strict=True))
' "${QWEN_EXO_MODEL_PATH}/config.json")"
fi
if [[ -z "${QWEN_EXO_NATIVE_PLE_DISK_PATH}" ]]; then
  QWEN_EXO_NATIVE_PLE_DISK_PATH="${QWEN_EXO_MODEL_PATH}"
fi
if [[ ! -d "${QWEN_EXO_NATIVE_PLE_DISK_PATH}" ]]; then
  echo "Native PLE directory not found: ${QWEN_EXO_NATIVE_PLE_DISK_PATH}" >&2
  exit 1
fi

mkdir -p \
  "${QWEN_EXO_DATA_PATH}/home" \
  "${QWEN_EXO_DATA_PATH}/triton-cache" \
  "${QWEN_EXO_DATA_PATH}/flashinfer-cache"

declare -A mounted_paths=()
mounts=()
add_mount() {
  local path="$1"
  local mode="$2"
  if [[ -z "${mounted_paths[${path}]:-}" ]]; then
    mounted_paths["${path}"]=1
    mounts+=( -v "${path}:${path}${mode}" )
  fi
}
add_mount "${QWEN_EXO_DATA_PATH}" ""
add_mount "${QWEN_EXO_MODEL_CATALOG_PATH}" ":ro"
if [[ -n "${QWEN_EXO_MODEL_CATALOG_EXTRA_PATHS:-}" ]]; then
  IFS=':' read -r -a extra_catalog_roots <<< "${QWEN_EXO_MODEL_CATALOG_EXTRA_PATHS}"
  for root in "${extra_catalog_roots[@]}"; do
    [[ -n "${root}" ]] && add_mount "${root}" ":ro"
  done
fi
add_mount "${QWEN_EXO_MODEL_PATH}" ":ro"
add_mount "${QWEN_EXO_NATIVE_PLE_DISK_PATH}" ":ro"
# Adapter, training base profile, serving PLE and any extra model paths the
# profile config points at must stay visible at their recorded absolute paths.
while IFS= read -r dependency; do
  [[ -n "${dependency}" && -e "${dependency}" ]] || continue
  add_mount "${dependency}" ":ro"
done < <(python3 -c '
import json, sys
from pathlib import Path
config = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
adapter = config.get("qwen_exo_native_mid_lora")
if isinstance(adapter, dict):
    for key in ("adapter_path", "base_profile"):
        value = adapter.get(key)
        if isinstance(value, str):
            print(Path(value).resolve())
    serving = adapter.get("serving_ple")
    if isinstance(serving, dict) and isinstance(serving.get("model_path"), str):
        print(Path(serving["model_path"]).resolve())
' "${QWEN_EXO_MODEL_PATH}/config.json")

env_args=()
add_env() {
  env_args+=( -e "$1=$2" )
}
for name in \
  QWEN_EXO_MODEL_PATH QWEN_EXO_DATA_PATH QWEN_EXO_MODEL_CATALOG_PATH \
  QWEN_EXO_HOST QWEN_EXO_PORT QWEN_EXO_SERVED_MODEL_NAME \
  QWEN_EXO_CONTEXT_LENGTH QWEN_EXO_QUANTIZATION QWEN_EXO_DTYPE \
  QWEN_EXO_KV_CACHE_DTYPE QWEN_EXO_MEM_FRACTION_STATIC \
  QWEN_EXO_MAX_RUNNING_REQUESTS QWEN_EXO_MAX_TOTAL_TOKENS \
  QWEN_EXO_MAX_PREFILL_TOKENS QWEN_EXO_CHUNKED_PREFILL_SIZE \
  QWEN_EXO_CUDA_GRAPH_MAX_BS QWEN_EXO_CUDA_GRAPH_BACKEND_DECODE \
  QWEN_EXO_CUDA_GRAPH_BACKEND_PREFILL QWEN_EXO_HOST_KV_CACHE \
  QWEN_EXO_MOE_RUNNER_BACKEND QWEN_EXO_SPECULATIVE_ALGORITHM \
  QWEN_EXO_SPECULATIVE_DRAFT_MODEL_PATH QWEN_EXO_SPECULATIVE_NUM_STEPS \
  QWEN_EXO_SPECULATIVE_EAGLE_TOPK QWEN_EXO_SPECULATIVE_NUM_DRAFT_TOKENS \
  QWEN_EXO_SPECULATIVE_DRAFT_MODEL_QUANTIZATION \
  QWEN_EXO_SPECULATIVE_MOE_RUNNER_BACKEND \
  QWEN_EXO_SPECULATIVE_USE_REJECTION_SAMPLING \
  QWEN_EXO_SPECULATIVE_ACCEPT_THRESHOLD_SINGLE \
  QWEN_EXO_SPECULATIVE_ACCEPT_THRESHOLD_ACC \
  QWEN_EXO_QWEN4_RK_LOOP QWEN_EXO_QWEN4_RK_LOOP_STEPS QWEN_EXO_SM121_KERNEL_CANDIDATES \
  QWEN_EXO_SM121_JOINT_A_PREFILL QWEN_EXO_SM121_PERSISTENT_MOE \
  QWEN_EXO_ROUTED_FINISH_FUSION QWEN_EXO_NATIVE_ROUTED_GROUPED_GEMM \
  QWEN_EXO_NATIVE_ROUTED_INPUT_REUSE QWEN_EXO_NATIVE_ROUTED_TENSORCORE \
  QWEN_EXO_NATIVE_PLE_DISK_PATH; do
  add_env "${name}" "${!name}"
done
if [[ -n "${QWEN_EXO_MODEL_CATALOG_EXTRA_PATHS:-}" ]]; then
  add_env QWEN_EXO_MODEL_CATALOG_EXTRA_PATHS "${QWEN_EXO_MODEL_CATALOG_EXTRA_PATHS}"
fi
# Forward any other explicitly configured QWEN_EXO_* knob (breakable prefill,
# PLE cache/advice, Mamba cache, thinking budgets, ...).
while IFS='=' read -r name value; do
  case "${name}" in
    QWEN_EXO_IMAGE|QWEN_EXO_CONTAINER|QWEN_EXO_SOURCE_PATH|QWEN_EXO_PYTHON|\
    QWEN_EXO_PYTHON_EXECUTABLE) continue ;;
  esac
  added=0
  for ((index=0; index<${#env_args[@]}; index+=2)); do
    [[ "${env_args[index]}" == "-e" && "${env_args[index+1]}" == "${name}="* ]] && added=1 && break
  done
  (( added == 0 )) && add_env "${name}" "${value}"
done < <(env | grep '^QWEN_EXO_' | sort)

# Graph head control stays private; only the selected RDMA device is exposed.
if [[ -n "${QWEN_EXO_GB10_GRAPH_HEAD_DIR:-}" ]]; then
  head_dir=$QWEN_EXO_GB10_GRAPH_HEAD_DIR
  if [[ $head_dir != /* || ! -S $head_dir/relay.sock || ! -f $head_dir/libgb10_graph_head.so ]]; then
    echo 'Expected absolute GB10 head directory with relay.sock and libgb10_graph_head.so' >&2
    exit 1
  fi
  add_mount "$head_dir" ':ro'
  mounts+=(--ulimit memlock=-1:-1)
  : "${UCX_NET_DEVICES:?Select the private RDMA device and port, e.g. mlx5_0:1}"
  [[ $UCX_NET_DEVICES =~ ^[a-zA-Z0-9_.-]+:[1-9][0-9]*$ ]] || exit 1
  verbs=(/sys/class/infiniband/"${UCX_NET_DEVICES%:*}"/device/infiniband_verbs/uverbs*)
  [[ ${#verbs[@]} == 1 && -c /dev/infiniband/${verbs[0]##*/} ]] || {
    echo 'Expected exactly one matching verbs device' >&2; exit 1;
  }
  mounts+=(--device "/dev/infiniband/${verbs[0]##*/}")
  add_env UCX_NET_DEVICES "$UCX_NET_DEVICES"
  add_env UCX_TLS rc,self
  add_env UCX_RNDV_THRESH 1048576
  if [[ -n "${UCX_IB_GID_INDEX:-}" ]]; then add_env UCX_IB_GID_INDEX "$UCX_IB_GID_INDEX"; fi
fi
if [[ -n "${QWEN_EXO_SPECULATIVE_TOKEN_MAP:-}" ]]; then
  [[ $QWEN_EXO_SPECULATIVE_TOKEN_MAP = /* && -f $QWEN_EXO_SPECULATIVE_TOKEN_MAP ]] || {
    echo 'Expected an absolute draft vocabulary map path' >&2; exit 1;
  }
  add_mount "$QWEN_EXO_SPECULATIVE_TOKEN_MAP" ':ro'
fi

add_env QWEN_EXO_NATIVE 1
add_env QWEN_EXO_PYTHON "${QWEN_EXO_PYTHON_EXECUTABLE}"
add_env QWEN_EXO_SOURCE_PATH /sgl-workspace/sglang
add_env PYTHONPATH /sgl-workspace/sglang/python
add_env PYTHONDONTWRITEBYTECODE 1
add_env HOME "${QWEN_EXO_DATA_PATH}/home"
add_env OMP_NUM_THREADS 4
add_env TRITON_CACHE_DIR "${QWEN_EXO_DATA_PATH}/triton-cache"
add_env FLASHINFER_WORKSPACE_BASE "${QWEN_EXO_DATA_PATH}/flashinfer-cache"

exec docker run --rm --name "${QWEN_EXO_CONTAINER}" \
  --label qwen-exo-server=dgx-spark \
  --runtime=runc --gpus all --network=host --ipc=host \
  --user "$(id -u):$(id -g)" \
  --read-only --memory=116g --memory-swap=116g \
  --tmpfs /tmp:rw,exec,size=8g \
  --ulimit memlock=-1:-1 --ulimit stack=67108864:67108864 \
  "${mounts[@]}" \
  -v "${QWEN_EXO_SOURCE_PATH}:/sgl-workspace/sglang:ro" \
  "${env_args[@]}" \
  --entrypoint /bin/bash "${QWEN_EXO_IMAGE}" \
  /sgl-workspace/sglang/scripts/qwen_exo/launch_js4090.sh

#!/usr/bin/env bash
set -euo pipefail
root=/home/sssa/zz/dgx-eval
profile="${DGX_EVAL_PROFILE:-$root/profile}"
source="${DGX_EVAL_SOURCE:-$root/source}"
# A replica shares only the read-only profile/source; never another server's sessions or caches.
work="${DGX_EVAL_WORKDIR:-$root}"
port="${DGX_EVAL_PORT:-30080}"
name="${DGX_EVAL_CONTAINER_NAME:-qwen-dgx-eval}"
mounts=( -v "$root:$root" )
if [[ "$work" != "$root" ]]; then
  [[ "$work" = /* && -d "$work/runtime" ]] || { echo 'Missing absolute private replica runtime' >&2; exit 1; }
  mounts=( -v "$root:$root:ro" -v "$work:$work" )
fi
extra_args=()
if [[ -n "${DGX_EVAL_DRAFT_VOCAB_MAP:-}" ]]; then
  extra_args+=( --draft-vocab-map "${DGX_EVAL_DRAFT_VOCAB_MAP}" )
fi
case "${DGX_EVAL_SM121_KERNEL_CANDIDATES:-0}" in
  0) ;;
  1) extra_args+=( --sm121-kernel-candidates ) ;;
  *) echo "DGX_EVAL_SM121_KERNEL_CANDIDATES must be 0 or 1." >&2; exit 1 ;;
esac
case "${DGX_EVAL_PERSISTENT_MOE:-0}" in
  0) ;;
  1) extra_args+=( --sm121-persistent-moe ) ;;
  *) echo "DGX_EVAL_PERSISTENT_MOE must be 0 or 1." >&2; exit 1 ;;
esac
case "${DGX_EVAL_ROUTED_FINISH_FUSION:-0}" in
  0) ;;
  1) extra_args+=( --routed-finish-fusion ) ;;
  *) echo "DGX_EVAL_ROUTED_FINISH_FUSION must be 0 or 1." >&2; exit 1 ;;
esac
case "${DGX_EVAL_JOINT_A_PREFILL:-0}" in
  0) ;;
  1) extra_args+=( --sm121-joint-a-prefill ) ;;
  *) echo "DGX_EVAL_JOINT_A_PREFILL must be 0 or 1." >&2; exit 1 ;;
esac
case "${DGX_EVAL_DRAFT_INT8:-0}" in
  0) ;;
  1) extra_args+=( --sm121-draft-int8 ) ;;
  *) echo "DGX_EVAL_DRAFT_INT8 must be 0 or 1." >&2; exit 1 ;;
esac
case "${DGX_EVAL_ROUTED_INPUT_REUSE:-0}" in
  0) ;;
  1) extra_args+=( --native-routed-input-reuse ) ;;
  *) echo "DGX_EVAL_ROUTED_INPUT_REUSE must be 0 or 1." >&2; exit 1 ;;
esac
case "${DGX_EVAL_ROUTED_TENSORCORE:-0}" in
  0) ;;
  1) extra_args+=( --native-routed-tensorcore ) ;;
  *) echo "DGX_EVAL_ROUTED_TENSORCORE must be 0 or 1." >&2; exit 1 ;;
esac
case "${DGX_EVAL_ROUTED_GROUPED_GEMM:-0}" in
  0) ;;
  1) extra_args+=( --native-routed-grouped-gemm ) ;;
  *) echo "DGX_EVAL_ROUTED_GROUPED_GEMM must be 0 or 1." >&2; exit 1 ;;
esac
case "${DGX_EVAL_BREAKABLE_PREFILL:-0}" in
  0) ;;
  1) extra_args+=( --sm121-breakable-prefill ) ;;
  *) echo "DGX_EVAL_BREAKABLE_PREFILL must be 0 or 1." >&2; exit 1 ;;
esac
extra_args+=( --ple-raw-cache-mib "${DGX_EVAL_PLE_RAW_CACHE_MIB:-0}" )
extra_args+=( --ple-mmap-advice "${DGX_EVAL_PLE_MMAP_ADVICE:-normal}" )
placement="${DGX_EVAL_PLE_PLACEMENT:-mmap}"
case "$placement" in
  mmap|gpu|sharded) ;;
  *) echo 'DGX_EVAL_PLE_PLACEMENT must be mmap, gpu, or sharded.' >&2; exit 1 ;;
esac
extra_args+=( --ple-placement "$placement" )
if [[ -n "${DGX_EVAL_PLE_GPU_MIN_FREE_GIB:-}" ]]; then
  [[ "$placement" = gpu ]] || { echo 'PLE GPU reserve requires gpu placement.' >&2; exit 1; }
  extra_args+=( --ple-gpu-min-free-gib "$DGX_EVAL_PLE_GPU_MIN_FREE_GIB" )
fi
if [[ -n "${DGX_EVAL_PLE_MANIFEST_SHA256:-}" ]]; then
  extra_args+=( --ple-manifest-sha256 "$DGX_EVAL_PLE_MANIFEST_SHA256" )
fi
if [[ "$placement" != mmap ]]; then
  [[ -n "${DGX_EVAL_PLE_MANIFEST_SHA256:-}" ]] || { echo 'Resident/sharded PLE requires a manifest SHA256.' >&2; exit 1; }
  [[ "${DGX_EVAL_PLE_RAW_CACHE_MIB:-0}" = 0 && "${DGX_EVAL_PLE_MMAP_ADVICE:-normal}" = normal ]] || {
    echo 'Resident/sharded PLE cannot use mmap cache/advice.' >&2; exit 1;
  }
fi
private_host="${DGX_EVAL_PLE_PRIVATE_HOST_DIR:-}"
private_container="${DGX_EVAL_PLE_PRIVATE_CONTAINER_DIR:-}"
sharded_config="${DGX_EVAL_PLE_SHARDED_CONFIG:-}"
sharded_sha="${DGX_EVAL_PLE_SHARDED_CONFIG_SHA256:-}"
identity_args=()
if [[ "$placement" = sharded ]]; then
  [[ -n "$sharded_config" && -n "$sharded_sha" && -n "$private_host" && -n "$private_container" ]] || {
    echo 'Sharded PLE requires config, config SHA256 and both private directory mapping controls.' >&2; exit 1;
  }
  [[ "$private_host" = /* && "$private_host" != / && -d "$private_host" && ! -L "$private_host" && "$private_host" != *:* && "$private_host" != *,* ]] || {
    echo 'PLE private host directory must be an absolute dedicated directory.' >&2; exit 1;
  }
  [[ "$private_container" = /* && "$private_container" != / && "$private_container" != *:* && "$private_container" != *,* && "$private_container" != */../* && "$private_container" != */.. ]] || {
    echo 'PLE private container directory must be an absolute dedicated path.' >&2; exit 1;
  }
  private_host="${private_host%/}"
  private_container="${private_container%/}"
  [[ "${sharded_config%/*}" = "$private_container" && -f "$private_host/${sharded_config##*/}" ]] || {
    echo 'Sharded config must be a direct file in the explicitly mapped private directory.' >&2; exit 1;
  }
  mounts+=( -v "$private_host:$private_container:ro" )
  extra_args+=( --ple-sharded-config "$sharded_config" --ple-sharded-config-sha256 "$sharded_sha" )
  identity_args=( --hostname "$(hostname)" )
elif [[ -n "$private_host$private_container$sharded_config$sharded_sha" ]]; then
  echo 'Sharded config/private mapping controls require sharded PLE placement.' >&2; exit 1
fi
head_names=( ADDR PORT SESSION_ID RANK0_NODE RANK1_NODE )
head_flags=( addr port session-id rank0-node rank1-node )
head_count=0
for index in "${!head_names[@]}"; do
  variable="DGX_EVAL_HEAD_TP_${head_names[$index]}"
  value="${!variable:-}"
  if [[ -n "$value" ]]; then
    head_count=$((head_count + 1))
    extra_args+=( "--head-tp-${head_flags[$index]}" "$value" )
  fi
done
if (( head_count != 0 )) || [[ -n "${DGX_EVAL_HEAD_TP_TIMEOUT:-}" ]]; then
  (( head_count == 5 )) || { echo 'Head TP requires ADDR, PORT, SESSION_ID, RANK0_NODE and RANK1_NODE together.' >&2; exit 1; }
  [[ "${DGX_EVAL_BREAKABLE_PREFILL:-0}" = 0 ]] || { echo 'Head TP requires eager prefill/decode.' >&2; exit 1; }
  [[ "$DGX_EVAL_HEAD_TP_RANK0_NODE" = "$(hostname)" ]] || { echo 'Head TP rank-zero node must equal the actual host name.' >&2; exit 1; }
  if [[ -n "${DGX_EVAL_HEAD_TP_TIMEOUT:-}" ]]; then
    extra_args+=( --head-tp-timeout "$DGX_EVAL_HEAD_TP_TIMEOUT" )
  fi
  identity_args=( --hostname "$(hostname)" )
fi
extra_args+=( --mtp-steps "${DGX_EVAL_MTP_STEPS:-3}" )
exec docker run --rm --name "$name" \
  --label qwen-exo-evaluation=dgx \
  --runtime=runc --gpus all --network=host --ipc=host \
  "${identity_args[@]}" \
  --user "$(id -u):$(id -g)" \
  --read-only --memory=116g --memory-swap=116g \
  --tmpfs /tmp:rw,exec,size=8g \
  --ulimit memlock=-1:-1 --ulimit stack=67108864:67108864 \
  "${mounts[@]}" \
  -v "$source:/workspace:ro" \
  -v /home/sssa/zz/training-env-250k/container-home:/root:ro \
  -v /home/sssa/zz/profiles/qwen38-flash-next-nvfp4-existing-ple:/root/autodl-tmp/qwen38-flash-next-nvfp4-existing-ple:ro \
  -v /home/sssa/zz/native-assets/original/qwen38-ple/table:/root/autodl-tmp/qwen38-ple/table:ro \
  -e PYTHONPATH=/workspace/python -e PYTHONDONTWRITEBYTECODE=1 \
  -e HOME=/tmp -e OMP_NUM_THREADS=4 \
  -e QWEN_EXO_MEMORY_ENABLED=0 \
  -e "TRITON_CACHE_DIR=$work/triton-cache" \
  -e "FLASHINFER_WORKSPACE_BASE=$work/flashinfer-cache" \
  --entrypoint python3 qwen-exo-booster:gb10-sm121 \
  /workspace/scripts/qwen_exo/serve_dgx_eval.py \
  --profile "$profile" --runtime "$work/runtime" \
  --key-file "$work/runtime/eval.key" --port "$port" "${extra_args[@]}"

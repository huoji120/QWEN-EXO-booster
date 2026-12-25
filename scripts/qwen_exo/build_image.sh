#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/../.." && pwd)"
cd "${repo_root}"

host_arch="$(uname -m)"
case "${host_arch}" in
  aarch64|arm64)
    # DGX Spark (GB10, SM121): same upstream SGLang commit as the x86_64 base.
    : "${QWEN_EXO_IMAGE:=qwen-exo-booster:gb10-sm121}"
    : "${QWEN_EXO_BASE_IMAGE:=lmsysorg/sglang@sha256:d4a984cdeb9846ef0d433d80e8fff55d527fa84f91c0eec2c62d9dea7ab26426}"
    : "${QWEN_EXO_CUDA_FAMILY:=13.0-sbsa}"
    ;;
  *)
    : "${QWEN_EXO_IMAGE:=qwen-exo-booster:sglang-v0.5.16-driver550}"
    : "${QWEN_EXO_BASE_IMAGE:=lmsysorg/sglang@sha256:30d09acc893b5647ea69fb63d5b30302e3f2199ac57c42d2e5c784cb6f2efdaf}"
    : "${QWEN_EXO_CUDA_FAMILY:=12.6-mvc-driver550}"
    ;;
esac

revision="$(git rev-parse HEAD)"
# Forward proxy settings to the build (pip downloads inside RUN steps).
proxy_build_args=()
for proxy_var in HTTP_PROXY HTTPS_PROXY http_proxy https_proxy NO_PROXY no_proxy; do
  if [[ -n "${!proxy_var:-}" ]]; then
    proxy_build_args+=( --build-arg "${proxy_var}=${!proxy_var}" )
  fi
done
docker build \
  --file docker/QWEN-EXO-booster.Dockerfile \
  --build-arg "SGLANG_BASE_IMAGE=${QWEN_EXO_BASE_IMAGE}" \
  --build-arg "QWEN_EXO_REVISION=${revision}" \
  --build-arg "QWEN_EXO_CUDA_FAMILY=${QWEN_EXO_CUDA_FAMILY}" \
  "${proxy_build_args[@]}" \
  --tag "${QWEN_EXO_IMAGE}" \
  .

# check_cuda.py is the x86_64 preflight; it defaults to the dual-RTX-4090 rig
# (SM89, 48 GB, CUDA 12.6) and honours the QWEN_EXO_EXPECT_* overrides.
if [[ "${host_arch}" != aarch64 && "${host_arch}" != arm64 ]]; then
  docker run --rm --gpus all \
    --env QWEN_EXO_EXPECT_GPU_COUNT \
    --env QWEN_EXO_EXPECT_CUDA_CAPABILITY \
    --env QWEN_EXO_MIN_DEVICE_MEMORY_BYTES \
    --env QWEN_EXO_EXPECT_TORCH_CUDA \
    "${QWEN_EXO_IMAGE}" \
    python3 /sgl-workspace/sglang/scripts/qwen_exo/check_cuda.py
fi

docker run --rm --gpus all \
  "${QWEN_EXO_IMAGE}" \
  python3 /sgl-workspace/sglang/scripts/qwen_exo/check_imports.py

docker run --rm --gpus all \
  "${QWEN_EXO_IMAGE}" \
  python3 /sgl-workspace/sglang/scripts/qwen_exo/check_kernels.py

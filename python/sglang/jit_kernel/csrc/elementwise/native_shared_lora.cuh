// SPDX-License-Identifier: Apache-2.0
// Native LoRA residual + SwiGLU epilogue. This is NOT packed-expert fusion.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <cstdint>

namespace {

__global__ void native_shared_lora_silu_kernel(
    bf16_t* out, const bf16_t* base, const float* gate_delta,
    const float* up_delta, int64_t total, int width, float scale) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const int64_t base_i = (i / width) * (2 * width) + i % width;
  // Match three separate PyTorch BF16 materialization boundaries, NOT an
  // FP32 residual add or FMA. In particular scale is after delta's BF16 cast.
  const float dg = __bfloat162float(__float2bfloat16_rn(gate_delta[i]));
  const float du = __bfloat162float(__float2bfloat16_rn(up_delta[i]));
  const float sg = __bfloat162float(__float2bfloat16_rn(__fmul_rn(dg, scale)));
  const float su = __bfloat162float(__float2bfloat16_rn(__fmul_rn(du, scale)));
  const float gate = __bfloat162float(__float2bfloat16_rn(
      __fadd_rn(__bfloat162float(base[base_i]), sg)));
  const float up = __bfloat162float(__float2bfloat16_rn(
      __fadd_rn(__bfloat162float(base[base_i + width]), su)));
  // Same precise expf and division as elementwise/activation.cuh on SM120.
  const float silu = __fdiv_rn(gate, __fadd_rn(1.0f, expf(-gate)));
  out[i] = __float2bfloat16_rn(__fmul_rn(silu, up));
}

void native_shared_lora_silu(
    tvm::ffi::TensorView out, tvm::ffi::TensorView base,
    tvm::ffi::TensorView gate_delta, tvm::ffi::TensorView up_delta, double scale) {
  using namespace host;
  SymbolicSize M{"M"}, N{"N"};
  SymbolicDevice dev;
  TensorMatcher({M, N}).with_dtype<bf16_t>().with_device<kDLCUDA>(dev).verify(out);
  TensorMatcher({M, N.unwrap() * 2}).with_dtype<bf16_t>().with_device<kDLCUDA>(dev).verify(base);
  TensorMatcher({M, N}).with_dtype<float>().with_device<kDLCUDA>(dev).verify(gate_delta);
  TensorMatcher({M, N}).with_dtype<float>().with_device<kDLCUDA>(dev).verify(up_delta);
  CHECK_HOST(N.unwrap() == 640) << "native shared LoRA requires width 640";
  const int64_t total = M.unwrap() * N.unwrap();
  if (!total) return;
  LaunchKernel(div_ceil(total, int64_t(256)), 256, dev.unwrap())(
      native_shared_lora_silu_kernel, static_cast<bf16_t*>(out.data_ptr()),
      static_cast<const bf16_t*>(base.data_ptr()),
      static_cast<const float*>(gate_delta.data_ptr()),
      static_cast<const float*>(up_delta.data_ptr()), total, int(N.unwrap()), float(scale));
}

}  // namespace

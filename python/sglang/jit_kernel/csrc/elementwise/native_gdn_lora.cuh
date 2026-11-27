// SPDX-License-Identifier: Apache-2.0
// Native rank16 GDN: preserve four FP32 GEMMs and fuse only their epilogue.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <cmath>
#include <cstdint>

namespace {

__global__ void native_gdn_lora_epilogue_kernel(
    bf16_t* out, const bf16_t* base, const float* first,
    const float* second, int64_t total, float scale) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  // Each boundary is observable in eager PyTorch. Never combine into an FMA
  // or cast each block separately before the ordered FP32 block sum.
  const float delta = __bfloat162float(__float2bfloat16_rn(__fadd_rn(first[i], second[i])));
  const float scaled = __bfloat162float(__float2bfloat16_rn(__fmul_rn(delta, scale)));
  out[i] = __float2bfloat16_rn(__fadd_rn(__bfloat162float(base[i]), scaled));
}

void native_gdn_lora_epilogue(
    tvm::ffi::TensorView out, tvm::ffi::TensorView base,
    tvm::ffi::TensorView first, tvm::ffi::TensorView second, double scale) {
  using namespace host;
  SymbolicSize M{"M"};
  SymbolicDevice dev;
  TensorMatcher({M, 2560}).with_dtype<bf16_t>().with_device<kDLCUDA>(dev).verify(out).verify(base);
  TensorMatcher({M, 2560}).with_dtype<float>().with_device<kDLCUDA>(dev).verify(first).verify(second);
  CHECK_HOST(M.unwrap() >= 1) << "native GDN LoRA requires positive rows";
  CHECK_HOST(std::isfinite(scale)) << "native GDN LoRA requires finite scale";
  const int64_t total = M.unwrap() * 2560;
  LaunchKernel(div_ceil(total, int64_t(256)), 256, dev.unwrap())(
      native_gdn_lora_epilogue_kernel, static_cast<bf16_t*>(out.data_ptr()),
      static_cast<const bf16_t*>(base.data_ptr()), static_cast<const float*>(first.data_ptr()),
      static_cast<const float*>(second.data_ptr()), total, float(scale));
}

}  // namespace

// Blocks have the same layout for both activation encodings.
#pragma once

#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::prefill::mxfp8 {
constexpr bool kI8Planes = false;
#include "mxfp8_scale.inc"
}  // namespace basalt::prefill::mxfp8

namespace basalt::prefill::mxi8 {
constexpr bool kI8Planes = BASALT_CUDA_CC < 100;
#include "mxfp8_scale.inc"
}  // namespace basalt::prefill::mxi8

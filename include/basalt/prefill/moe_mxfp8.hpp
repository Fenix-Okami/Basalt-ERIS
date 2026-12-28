// include/basalt/prefill/moe_mxfp8.hpp - the prompt path's native MXFP8 experts on the Blackwell FP8 block-scaled
// tensor cores (mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32).
// Weights stay in the pack's block_mxfp8 blocks (128 values = 4 UE8M0 scales + 128 E4M3 codes = 132 bytes, read in
// place from each expert's blob), or its MXFP4 blocks (32 values = a UE8M0 scale + 16 bytes of E2M1 pairs, fed to the
// tensor cores as E2M1 against E4M3 activations: W4A8); activations are rounded per 32-value block to E4M3 codes + UE8M0
// scales.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::prefill::mxfp8 {
#include "moe_mxfp8.inc"
}  // namespace basalt::prefill::mxfp8

namespace basalt::prefill::mxi8 {
#include "moe_mxfp8.inc"
}  // namespace basalt::prefill::mxi8

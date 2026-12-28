// include/basalt/prefill/mx8_dense.hpp - a prompt chunk's dense products against MXFP8 matrices (type 46, block_mxfp8:
// per 128 values 4 UE8M0 scales, then 128 E4M3 codes = 132 bytes) on the block-scaled FP8 tensor cores
// (mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32), the weights read in place.
//
// The activations are moe_mxfp8's planes (prefill/moe_mxfp8.hpp quantize_f16 / quantize_tokens: E4M3 codes [rows][cols],
// then UE8M0 scales [rows][cols / 32]). Each output is the same fixed-order FP32 chain over K as moe_mxfp8::run with
// n = 1 (one mma a 32-value block, in K order, from zero, both real block scales in the mma), so its bits are that
// product's, and a token row's bits depend on neither the token count nor the tile it falls in.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::prefill::mxfp8 {
#include "mx8_dense.inc"
}  // namespace basalt::prefill::mxfp8

namespace basalt::prefill::mxi8 {
#include "mx8_dense.inc"
}  // namespace basalt::prefill::mxi8

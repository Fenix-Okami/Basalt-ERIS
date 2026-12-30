// src/kernels/cuda/moe_int4.cu - one row's INT4_G128 expert products in top-k order.
// Split the four accumulation chains across MMA row groups to retain expert_tile.cuh's arithmetic.
#include "basalt/kernels/moe_ffn.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"
#include "kernels/cuda/expert_tile.cuh"

#include <cstdlib>

namespace basalt::kernels::moe {
namespace {
constexpr int H = 2048, F = 512, matrix_bytes = H * F / 128 * 66;

// Two consecutive nibbles in each byte, paired with the values eight channels later.
__device__ __forceinline__ void unpack(const uint8_t* row, int off, uint32_t& lo, uint32_t& hi) {
    const uint32_t s = *reinterpret_cast<const uint16_t*>(row + 64) * 0x00010001u;
    // Adjacent partial sums take adjacent bytes in each half. Load one
    // aligned pair per lane, then exchange the halves across those sums.
    const int at = (off & ~1) + 4 * (off & 1);
    const uint32_t a = *reinterpret_cast<const uint16_t*>(row + at);
    const uint32_t b = __shfl_xor_sync(0xffffffffu, a, 8);
    // Only bytes 0 and 2 survive the nibble masks below.
    const uint32_t pair = __byte_perm(a, b, (off & 1) ? 0x0105 : 0x0400);
    const auto convert = [=](uint32_t b) {
        // Half-precision 1024 + code, minus 1032, yields the signed weight before scaling.
        const uint32_t bits = (b & 0x000f000fu) | 0x64006400u;
        uint32_t u;
        asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(u) : "r"(bits), "r"(0x64086408u));
        return xt::hmul2_u(u, s);
    };
    lo = convert(pair);
    hi = convert(pair >> 4);
}

template<bool Gate>
__device__ __forceinline__ void product(const unsigned long long* table, const int32_t* ids, const float* x,
                                        uint16_t* hidden, float* out, int slot, int warp, int lane) {
    constexpr int K = Gate ? H : F, stride = K / 128 * 66;
    const int c = lane & 3;
    // MMA row group g carries channel g%2 and partial sum g/2. The matching activation
    // column is g with the low bit cleared. Its result lands in lane 4*g + g/2.
    const int g = lane >> 2, part = g >> 1;
    // The first eight MMA rows cover two output channels. The other eight cover
    // the corresponding up weights, or two more output channels in the down product.
    const int r = (Gate ? 2 : 4) * warp + (g & 1);
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(table[ids[slot]]);
    const uint8_t* w = blob + (Gate ? 0 : 2 * matrix_bytes) + r * stride;
    float d[4] = {};
#pragma unroll 1
    for (int k = 0; k < K / 128; ++k) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int col = k * 128 + 64 * j + 16 * c + 2 * part;
            uint32_t b0, b1;
            if constexpr (Gate) {
                const __half2 a = __floats2half2_rn(x[col], x[col + 8]);
                const __half2 b = __floats2half2_rn(x[col + 1], x[col + 9]);
                b0 = *reinterpret_cast<const uint32_t*>(&a);
                b1 = *reinterpret_cast<const uint32_t*>(&b);
            } else {
                const auto v = *reinterpret_cast<const uint2*>(hidden + slot * F + xt::xh_pos(col));
                b0 = v.x;
                b1 = v.y;
            }
            uint32_t a[4];
            const int off = 32 * j + 8 * c + part;
            unpack(w + k * 66, off, a[0], a[2]);
            unpack(w + k * 66 + (Gate ? matrix_bytes : 2 * stride), off, a[1], a[3]);
            xt::mma16816<false>(d, a, b0, b1);
        }
    }
    // Adjacent parts of the same channel differ by lane masks 9 and 18.
#pragma unroll
    for (int i = 0; i < 4; i += 2) {
        d[i] = __fadd_rn(d[i], __shfl_xor_sync(0xffffffffu, d[i], 9));
        d[i] = __fadd_rn(d[i], __shfl_xor_sync(0xffffffffu, d[i], 18));
    }
    if (lane == 0 || lane == 4) {
        if constexpr (Gate) {
            const float v = xt::swiglu(NativeExpertLayout{}, d[0], d[2]);
            hidden[slot * F + xt::xh_pos(r)] = __half_as_ushort(__float2half_rn(v));
        } else {
            out[slot * H + r] = d[0];
            out[slot * H + r + 2] = d[2];
        }
    }
}

template<bool Gate>
__global__ void int4_one(const unsigned long long* table, const int32_t* ids, const float* x, uint16_t* hidden, float* out) {
    pdl_wait();
    pdl_launch_dependents();
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    product<Gate>(table, ids, x, hidden, out, blockIdx.y, warp, threadIdx.x & 31);
}
}  // namespace

void int4_g128_one(const unsigned long long* table, const int32_t* ids, int used, const float* x,
                   uint16_t* h, float* y, void* stream) {
    constexpr int warps = 4;
    const auto st = (cudaStream_t) stream;
    launch_pdl(int4_one<true>, dim3(F / (2 * warps), used), dim3(32 * warps), 0, st, table, ids, x, h, y);
    launch_pdl(int4_one<false>, dim3(H / (4 * warps), used), dim3(32 * warps), 0, st, table, ids, x, h, y);
    const auto err = cudaGetLastError();
    if (err != cudaSuccess) {
        basalt::log::error("basalt", "INT4_G128 expert decode: %s", cudaGetErrorString(err));
        std::abort();
    }
}
}  // namespace basalt::kernels::moe

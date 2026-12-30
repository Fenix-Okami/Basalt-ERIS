// Q8 speech tower products for multiple independent voices.
// Adapted from APIPlant drama-rs 3dd8d74d, kernels/drama.cu (Apache-2.0).
// Keep each lane's rotation, float reduction tree and norm identical to the single-row product.
#include "basalt/models/qwen35/drama3.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace {
using Lane = Drama3ProjectionLane;
struct Group { Lane slots[8]; };

__device__ __forceinline__ float sum(float x) {
#pragma unroll
    for (int i = 16; i; i >>= 1) x += __shfl_xor_sync(0xffffffffu, x, i);
    return x;
}

__device__ __forceinline__ void normalize(Group g, const float4* w, float4* out, float eps, int b, int t) {
    const auto* x = reinterpret_cast<const float4*>(g.slots[b].x);
    __shared__ float shared[8];
    float ss = 0;
#pragma unroll
    for (int i = t; i < 512; i += 256) {
        const float4 v = x[i];
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    ss = sum(ss);
    if (!(t & 31)) shared[t >> 5] = ss;
    __syncthreads();
    const int lane = t & 31;
    const float inv = rsqrtf(sum(lane < 8 ? shared[lane] : 0.f) / 2048 + eps);
#pragma unroll
    for (int i = t; i < 512; i += 256) {
        const float4 v = x[i], r = w[i];
        out[b * 512 + i] = make_float4(v.x * inv * r.x, v.y * inv * r.y, v.z * inv * r.z, v.w * inv * r.w);
    }
}

__global__ void norm2048(Group g, const float4* w, float4* out, float eps) {
    normalize(g, w, out, eps, blockIdx.x, threadIdx.x);
}

template<int B>
__device__ __forceinline__ void dot(const int4* weight, const __half* scales, const Group& a, int row, int k, float (&acc)[B]) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int b = 0; b < B; ++b) acc[b] = 0;
#pragma unroll 2
    for (int i = 0; i < k / 512; ++i) {
        const int c = lane + i * 32;
        const int4 q = weight[row * (k / 16) + c];
        const float s = __half2float(scales[row * (k / 128) + c / 8]);
        float d[B] = {};
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
            const int j = (jj + (lane >> 1)) & 3;
            const int u = j == 0 ? q.x : j == 1 ? q.y : j == 2 ? q.z : q.w;
            const float w0 = (int8_t)u, w1 = (int8_t)(u >> 8), w2 = (int8_t)(u >> 16), w3 = (int8_t)(u >> 24);
#pragma unroll
            for (int b = 0; b < B; ++b) {
                const float4 v = reinterpret_cast<const float4*>(a.slots[b].x)[4 * c + j];
                d[b] += w0 * v.x + w1 * v.y + w2 * v.z + w3 * v.w;
            }
        }
#pragma unroll
        for (int b = 0; b < B; ++b) acc[b] += d[b] * s;
    }
#pragma unroll
    for (int b = 0; b < B; ++b) acc[b] = sum(acc[b]);
}

template<int B, bool Gate>
__device__ __forceinline__ void project_row(const int4* weight, const __half* scales, const Group& a, int n, int k, int r) {
    if (r >= n) return;
    float g[B];
    [[maybe_unused]] float u[B];
    dot<B>(weight, scales, a, r, k, g);
    if constexpr (Gate) dot<B>(weight, scales, a, r + n, k, u);
    if (!(threadIdx.x & 31)) {
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const auto& slot = a.slots[b];
            if constexpr (Gate) slot.y[r] = (g[b] / (1.f + expf(-g[b]))) * u[b];
            else slot.y[r] = g[b] + (slot.residual ? slot.residual[r] : 0.f);
        }
    }
}

template<int B, bool Gate>
__global__ void apply(const int4* weight, const __half* scales, Group a, int n, int k) {
    project_row<B, Gate>(weight, scales, a, n, k, (blockIdx.x * blockDim.x + threadIdx.x) >> 5);
}

template<int B>
void dispatch(const int4* w, const __half* s, const Group& g, int n, int k, bool gate, cudaStream_t stream) {
    const int blocks = (n + 3) / 4;
    if (gate) apply<B, true><<<blocks, 128, 0, stream>>>(w, s, g, n, k);
    else apply<B, false><<<blocks, 128, 0, stream>>>(w, s, g, n, k);
}
}  // namespace

extern "C" int drama3_project_q8_cuda(const int8_t* weights, const uint16_t* scale_bits, const float* norm,
                                      const Drama3ProjectionLane* lanes, float* tmp, int batch, int n, int k,
                                      int gate, float eps, void* stream) {
    // Keep each warp's accumulators bounded for wider batches. Both launches
    // run in order and can reuse the same eight rows of normalization scratch.
    if (batch == 12 || batch == 16) {
        if (!lanes) return (int) cudaErrorInvalidValue;
        for (int i = 0; i < batch; ++i)
            if (!lanes[i].x || !lanes[i].y || (gate && lanes[i].residual)) return (int) cudaErrorInvalidValue;
        int rc = drama3_project_q8_cuda(weights, scale_bits, norm, lanes, tmp, 8, n, k, gate, eps, stream);
        if (rc) return rc;
        return drama3_project_q8_cuda(weights, scale_bits, norm, lanes + 8, tmp, batch - 8, n, k, gate, eps, stream);
    }
    if (!weights || !scale_bits || !lanes || (batch != 2 && batch != 4 && batch != 8) ||
        (k != 2048 && k != 4096 && k != 6144) || n < 1 || n > 12288 ||
        (norm && (k != 2048 || !tmp || !(eps > 0.f))) || (gate && gate != 1))
        return (int) cudaErrorInvalidValue;
    Group g{};
    for (int i = 0; i < batch; ++i) {
        if (!lanes[i].x || !lanes[i].y || (gate && lanes[i].residual)) return (int) cudaErrorInvalidValue;
        g.slots[i] = lanes[i];
    }
    const auto st = static_cast<cudaStream_t>(stream);
    if (norm) {
        norm2048<<<batch, 256, 0, st>>>(g, reinterpret_cast<const float4*>(norm), reinterpret_cast<float4*>(tmp), eps);
        if (auto e = cudaGetLastError(); e != cudaSuccess) return (int) e;
        for (int i = 0; i < batch; ++i) g.slots[i].x = tmp + i * k;
    }
    const auto* w = reinterpret_cast<const int4*>(weights);
    const auto* scales = reinterpret_cast<const __half*>(scale_bits);
    if (batch == 2) dispatch<2>(w, scales, g, n, k, gate, st);
    else if (batch == 4) dispatch<4>(w, scales, g, n, k, gate, st);
    else dispatch<8>(w, scales, g, n, k, gate, st);
    return (int) cudaGetLastError();
}

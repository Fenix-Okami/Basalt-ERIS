// INT4_G128 products at the hybrid backbone's widths. Independently unpack the codes on the CPU.
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/expert_rows.hpp"
#include "basalt/kernels/moe_ffn.hpp"
#include "basalt/kernels/window_gemm.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
namespace k = basalt::kernels;
namespace wg = k::wgemm;
namespace moe = k::moe;
constexpr int H = 2048, F = 512, K = 8, T = 16;
std::mt19937 rng(7);

void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

template<class V> struct Buffer {
    V* p = nullptr;
    size_t n;
    explicit Buffer(size_t count) : n(count) { check(cudaMalloc(&p, n * sizeof(V))); }
    explicit Buffer(const std::vector<V>& a) : Buffer(a.size()) { check(cudaMemcpy(p, a.data(), n * sizeof(V), cudaMemcpyHostToDevice)); }
    ~Buffer() { cudaFree(p); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    std::vector<V> read() const {
        std::vector<V> a(n);
        check(cudaMemcpy(a.data(), p, n * sizeof(V), cudaMemcpyDeviceToHost));
        return a;
    }
};

struct Error {
    double max_abs = 0., max_ref = 0.;
    void add(double out, double ref) {
        if (!std::isfinite(out)) throw std::runtime_error("nonfinite output");
        max_abs = std::max(max_abs, std::abs(out - ref));
        max_ref = std::max(max_ref, std::abs(ref));
    }
    void report(const char* name, double tol) const {
        const double rel = max_abs / max_ref;
        std::printf("%s vs double: max abs %.7g, relative to peak %.7g\n", name, max_abs, rel);
        if (!(rel < tol)) throw std::runtime_error(name);
    }
};

template<class Fn> void bench(const char* name, size_t bytes, Fn run) {
    cudaEvent_t start, end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    for (int i = 0; i < 10; ++i) run();
    check(cudaEventRecord(start));
    for (int i = 0; i < 200; ++i) run();
    check(cudaEventRecord(end));
    check(cudaEventSynchronize(end));
    float ms;
    check(cudaEventElapsedTime(&ms, start, end));
    const double us = 1000. * ms / 200;
    std::printf("%s: %.2f us, %.1f effective GB/s (repeated weights)\n", name, us, bytes / us / 1000.);
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(end));
}

std::vector<uint8_t> weights(size_t n) {
    std::vector<uint8_t> w(n);
    for (size_t i = 0; i < n; i += 66) {
        for (int j = 0; j < 64; ++j) w[i + j] = (uint8_t) rng();
        const uint16_t s = __half_as_ushort(__float2half_rn((1 + rng() % 1024) * 0.000004f));
        std::memcpy(&w[i + 64], &s, 2);
    }
    return w;
}

template<class Read> double dot(const uint8_t* w, int cols, Read x, bool f16) {
    double sum = 0;
    for (int i = 0; i < cols; i += 128, w += 66) {
        uint16_t bits;
        std::memcpy(&bits, w + 64, 2);
        const float scale = __half2float(__ushort_as_half(bits));
        for (int j = 0; j < 128; ++j) {
            const float v = (((w[j / 2] >> (4 * (j % 2))) & 15) - 8) * scale;
            sum += (double) (f16 ? __half2float(__float2half_rn(v)) : v) * x(i + j);
        }
    }
    return sum;
}

void dense(int cols, int rows, bool residual) {
    const size_t stride = cols / 128 * 66;
    const auto w = weights(rows * stride);
    Buffer<uint8_t> d(w);
    std::vector<uint16_t> x(T * cols);
    for (auto& v : x) v = __bfloat16_as_ushort(__float2bfloat16_rn(std::normal_distribution<float>{}(rng)));
    Buffer<uint16_t> act(x);
    Buffer<float> y(T * rows);
    Buffer<uint16_t> z(T * rows);
    wg::Call c;
    c.fmt = wg::Format::Int4G128;
    c.K = cols;
    c.m[0] = {d.p, rows, nullptr, y.p, rows};
    if (residual) {
        c.epi = wg::Epilogue::AddBf16;
        c.m[0].y16 = z.p;
        check(cudaMemset(z.p, 0, z.n * 2));
    }
    wg::gemm(c, act.p, T, {}, nullptr);
    auto batch = y.read();
    auto bz = z.read();
    Error err;
    for (int t = 0; t < T; ++t) {
        if (residual) check(cudaMemset(z.p, 0, rows * 2));
        wg::gemm(c, act.p + (size_t) t * cols, 1, {}, nullptr);
        auto one = y.read();
        auto oz = z.read();
        for (int r = 0; r < rows; ++r) {
            const int at = t * rows + r;
            if (residual ? oz[r] != bz[at] : one[r] != batch[at]) throw std::runtime_error("window-dependent projection");
            if (t != 0) continue;
            const auto get = [&](int j) { return __bfloat162float(__ushort_as_bfloat16(x[j])); };
            const double ref = dot(&w[r * stride], cols, get, false);
            err.add(residual ? __bfloat162float(__ushort_as_bfloat16(bz[r])) : batch[r], ref);
        }
    }
    err.report(residual ? "output + BF16" : "qkv", residual ? .004 : 1e-5);
    bench(residual ? "output" : "qkv", w.size(), [&]{ wg::gemm(c, act.p, 1, {}, nullptr); });
}

void experts() {
    constexpr int E = 256, pairs = T * K;
    const size_t blob = moe::blob_bytes(H, F, 47), mat = blob / 3;
    const auto w = weights(K * blob);
    Buffer<uint8_t> d(w);
    const moe::Experts ex{d.p, blob, E, H, F, 47};
    std::vector<unsigned long long> table(E);
    std::vector<int32_t> ids(pairs);
    for (int i = 0; i < K; ++i) table[31 * i] = (uintptr_t) (d.p + i * blob);
    for (int i = 0; i < pairs; ++i) ids[i] = 31 * ((i + i / K) % K);
    Buffer<unsigned long long> ptr(pairs), addresses(table);
    Buffer<int32_t> choices(ids), start(pairs + 2), groups(1), dst(pairs), tok(pairs);
    std::vector<float> host(T * H);
    for (auto& v : host) v = std::normal_distribution<float>{}(rng);
    Buffer<float> x(host), y(pairs * H);
    Buffer<uint16_t> xh(T * H), h(pairs * F);
    auto run = [&](int t, int n) {
        k::moe_plan(choices.p + t * K, n, K, E, addresses.p, ptr.p, start.p, groups.p, dst.p, tok.p, nullptr);
        const moe::TilePlan plan{ptr.p, start.p, groups.p, dst.p, tok.p, n * K};
        moe::gate_up_tile(ex, plan, x.p + t * H, n, xh.p, h.p, nullptr);
        moe::down_tile(ex, plan, h.p, y.p, nullptr);
    };
    run(0, T);
    const auto batch = y.read();
    Error ge, de;
    for (int t = 0; t < T; ++t) {
        run(t, 1);
        const auto one = y.read();
        if (!std::equal(one.begin(), one.begin() + K * H, batch.begin() + t * K * H))
            throw std::runtime_error("window-dependent routed output");
        if (t != 0) continue;
        const auto mid = h.read();
        const auto order = dst.read();
        const auto get = [&](int j) { return __half2float(__float2half_rn(host[j])); };
        for (int i = 0; i < K; ++i) {
            const int e = order[i];
            const auto* base = &w[e * blob];
            const auto hval = [&](int j) { return __half2float(__ushort_as_half(mid[i * F + k::xt::xh_pos(j)])); };
            for (int r = 0; r < F; ++r) {
                const auto* row = base + r * (H / 128 * 66);
                const double g = dot(row, H, get, true), u = dot(row + mat, H, get, true);
                ge.add(hval(r), g * u / (1. + std::exp(-g)));
            }
            for (int r = 0; r < H; ++r)
                de.add(one[e * H + r], dot(base + 2 * mat + r * (F / 128 * 66), F, hval, true));
        }
    }
    ge.report("gate/up + FP16", .001);
    de.report("down", .0001);
    bench("routed FFN", K * blob, [&]{ run(0, 1); });
}
}  // namespace

int main() try {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || !n) return 77;
    dense(H, 8192, false);
    dense(4096, H, true);
    experts();
    return 0;
} catch (const std::exception& e) {
    std::printf("INT4_G128: %s\n", e.what());
    return 1;
}

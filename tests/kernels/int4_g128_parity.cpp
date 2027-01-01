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

// Replay the same launch sequence as decode with a rotating weight set larger than L2.
constexpr int rotations = 32, passes = 10;
template<class Fn> void bench(const char* name, size_t bytes, Fn run) {
    cudaEvent_t start, end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    run(stream, 0);
    check(cudaStreamSynchronize(stream));
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < rotations; ++i) run(stream, i);
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphInstantiate(&exec, graph, 0));
    check(cudaGraphLaunch(exec, stream));
    check(cudaEventRecord(start, stream));
    for (int i = 0; i < passes; ++i) check(cudaGraphLaunch(exec, stream));
    check(cudaEventRecord(end, stream));
    check(cudaEventSynchronize(end));
    float ms;
    check(cudaEventElapsedTime(&ms, start, end));
    const double us = 1000. * ms / (rotations * passes);
    std::printf("%s: %.2f us, %.1f effective GB/s (rotating weights)\n", name, us, bytes / us / 1000.);
    check(cudaGraphExecDestroy(exec));
    check(cudaGraphDestroy(graph));
    check(cudaStreamDestroy(stream));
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
    const auto batch = residual ? std::vector<float>{} : y.read();
    const auto bz = residual ? z.read() : std::vector<uint16_t>{};
    // Check full prefill windows and every possible short final window against the same rows.
    for (int n = 2; n < T; ++n) {
        if (residual) check(cudaMemset(z.p, 0, z.n * sizeof(uint16_t)));
        else check(cudaMemset(y.p, 0, y.n * sizeof(float)));
        wg::gemm(c, act.p, n, {}, nullptr);
        if (residual ? std::memcmp(z.read().data(), bz.data(), n * rows * sizeof(uint16_t))
                     : std::memcmp(y.read().data(), batch.data(), n * rows * sizeof(float)))
            throw std::runtime_error("window-dependent projection tail");
    }
    Error err;
    for (int t = 0; t < T; ++t) {
        if (residual) check(cudaMemset(z.p, 0, rows * 2));
        wg::gemm(c, act.p + (size_t) t * cols, 1, {}, nullptr);
        const auto one = residual ? std::vector<float>{} : y.read();
        const auto oz = residual ? z.read() : std::vector<uint16_t>{};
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
    if (!residual) {
        // Head boundaries need not line up with a warp block. Exercise nonzero float residuals
        // and the full output stride across a three-matrix projection.
        auto grouped = c;
        grouped.epi = wg::Epilogue::Add;
        grouped.n = 3;
        const int ends[] = {0, rows / 2 - 1, rows - 3, rows};
        for (int m = 0; m < grouped.n; ++m)
            grouped.m[m] = {d.p + ends[m] * stride, ends[m + 1] - ends[m], nullptr, y.p + ends[m], rows};
        std::vector<float> prev(T * rows, 0.125f);
        check(cudaMemcpy(y.p, prev.data(), prev.size() * sizeof(float), cudaMemcpyHostToDevice));
        wg::gemm(grouped, act.p, 8, {}, nullptr);
        for (int i = 0; i < 8 * rows; ++i) prev[i] += batch[i];
        if (prev != y.read()) throw std::runtime_error("grouped projection add");
    }
    Buffer<uint8_t> pool(rotations * w.size());
    for (int i = 0; i < rotations; ++i)
        check(cudaMemcpy(pool.p + i * w.size(), d.p, w.size(), cudaMemcpyDeviceToDevice));
    const auto project = [&](int n, void* st, int i) {
        c.m[0].w = pool.p + i * w.size();
        wg::gemm(c, act.p, n, {}, st);
    };
    bench(residual ? "output T=1" : "qkv T=1", w.size(), [&](void* st, int i) { project(1, st, i); });
    bench(residual ? "output T=8" : "qkv T=8", w.size(), [&](void* st, int i) { project(8, st, i); });
}

// An eight-way tie can span every warp. Underflow must still return distinct experts.
void routing() {
    constexpr int E = 256, ld = E + 1;
    std::vector<float> scores(3 * ld, 0.0f);
    scores[ld + 191] = 1000.f;
    for (int k = 0; k < K; ++k) scores[2 * ld + 31 + 32 * k] = 2.0f;
    Buffer<float> logits(scores), weights(3 * K);
    Buffer<int32_t> ids(3 * K);
    Buffer<uint32_t> uses(std::vector<uint32_t>(E, 1));
    moe::top_k(logits.p, ld, 3, E, K, ids.p, weights.p, nullptr, uses.p);
    const auto id = ids.read();
    std::vector<uint32_t> chosen(E, 1);
    for (const auto e : id) ++chosen[e];
    if (uses.read() != chosen) throw std::runtime_error("expert counters differ from the choices");
    const auto wt = weights.read();
    for (int k = 0; k < K; ++k) {
        if (id[k] != k || wt[k] != 0.125f || id[K + k] != (k == 0 ? 191 : k - 1) ||
            wt[K + k] != (k == 0 ? 1.f : 0.f) || id[2 * K + k] != 31 + 32 * k)
            throw std::runtime_error("top-eight tie or softmax underflow");
    }
    std::mt19937 gen(31);
    std::vector<float> x(2 * H), shared(2 * H), y(2 * K * H);
    std::vector<uint16_t> w(ld * H), r(2 * H);
    auto draw = [&] { return (int(gen() % 1025) - 512) / 256.f; };
    for (auto& v : x) v = draw();
    for (auto& v : shared) v = draw();
    for (auto& v : y) v = draw();
    for (auto& v : w) v = __bfloat16_as_ushort(__float2bfloat16_rn(draw()));
    for (auto& v : r) v = __bfloat16_as_ushort(__float2bfloat16_rn(draw()));
    Buffer<float> in(x), side(shared), expert(y), one(ld), two(2 * ld);
    Buffer<uint16_t> router(w), a(r), b(r);
    moe::router(in.p, router.p, 1, H, ld, one.p, ld, nullptr);
    moe::router(in.p, router.p, 2, H, ld, two.p, ld, nullptr);
    if (std::memcmp(one.read().data(), two.read().data(), ld * sizeof(float)))
        throw std::runtime_error("single-row router differs from batch");
    moe::combine(a.p, expert.p, weights.p, one.p + E, ld, side.p, 1, K, H, nullptr);
    moe::combine(b.p, expert.p, weights.p, two.p + E, ld, side.p, 2, K, H, nullptr);
    if (std::memcmp(a.read().data(), b.read().data(), H * sizeof(uint16_t)))
        throw std::runtime_error("single-row combine differs from batch");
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
    auto run = [&](int t, int n, void* st = nullptr) {
        k::moe_plan(choices.p + t * K, n, K, E, addresses.p, ptr.p, start.p, groups.p, dst.p, tok.p, st);
        const moe::TilePlan plan{ptr.p, start.p, groups.p, dst.p, tok.p, n * K};
        moe::gate_up_tile(ex, plan, x.p + t * H, n, xh.p, h.p, st);
        moe::down_tile(ex, plan, h.p, y.p, st);
    };
    auto direct = [&](int t, void* st = nullptr) {
        moe::int4_g128_one(addresses.p, choices.p + t * K, K, x.p + t * H, h.p, y.p, st);
    };
    run(0, T);
    const auto batch = y.read();
    const auto batch_mid = h.read();
    const auto batch_dst = dst.read();
    std::vector<int> entry(pairs);
    for (int i = 0; i < pairs; ++i) entry.at(batch_dst[i]) = i;
    Error ge, de;
    for (int t = 0; t < T; ++t) {
        check(cudaMemset(y.p, 0, K * H * sizeof(float)));
        check(cudaMemset(h.p, 0, K * F * sizeof(uint16_t)));
        direct(t);
        const auto direct_mid = h.read();
        for (int k = 0; k < K; ++k) {
            const int at = entry[t * K + k] * F;
            if (std::memcmp(direct_mid.data() + k * F, batch_mid.data() + at, F * sizeof(uint16_t)))
                throw std::runtime_error("direct gate/up mismatch");
        }
        if (std::memcmp(y.read().data(), batch.data() + t * K * H, K * H * sizeof(float)))
            throw std::runtime_error("direct expert mismatch");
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
    // Give consecutive calls disjoint sets of eight experts, keeping the grouped control.
    Buffer<uint8_t> pool(T * w.size());
    for (int i = 0; i < T; ++i)
        check(cudaMemcpy(pool.p + i * w.size(), d.p, w.size(), cudaMemcpyDeviceToDevice));
    for (int i = 0; i < pairs; ++i) {
        table[i] = (uintptr_t) (pool.p + i * blob);
        ids[i] = i;
    }
    check(cudaMemcpy(choices.p, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    check(cudaMemcpy(addresses.p, table.data(), table.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice));
    bench("direct FFN T=1", K * blob, [&](void* st, int i) { direct(i % T, st); });
    bench("routed FFN T=1", K * blob, [&](void* st, int i) { run(i % T, 1, st); });
    bench("routed FFN T=8", 8 * K * blob, [&](void* st, int i) { run(8 * (i % 2), 8, st); });
}
}  // namespace

int main() try {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || !n) return 77;
    dense(H, 8192, false);
    dense(4096, H, true);
    routing();
    experts();
    return 0;
} catch (const std::exception& e) {
    std::printf("INT4_G128: %s\n", e.what());
    return 1;
}

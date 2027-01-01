// Compare a whole sequence of token IDs with an embedded prefix and cached feedback steps.
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/models/qwen35/drama3.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
// Fish's single-speaker "Hello." prompt, each segment tokenized separately.
constexpr int32_t ids[] = {248045, 8678, 198, 13761, 279, 3766, 1414, 310, 8540, 248046, 198,
                           248045, 846, 198, 248083, 21251, 13, 248046, 198, 248045, 74455, 198, 248081};
constexpr int n = (int) std::size(ids), width = 2048;

void check(int status) {
    if (status != 0) throw std::runtime_error(drama3_error());
}

void gpu(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

// Hold the input fixed and vary only the widths and boundaries of the causal windows.
void check_prefixes(Drama3Session* h, const std::vector<float>& rows, const std::vector<float>& hidden,
                    const std::array<float, 4097>& logits) {
    std::vector<float> single(rows.size()), batch(rows.size());
    std::vector<std::array<float, 4097>> scores(n);
    check(drama3_prefill_embeddings(h, rows.data(), 1, single.data(), scores[0].data()));
    for (int i = 1; i < n; ++i)
        check(drama3_step(h, rows.data() + i * width, single.data() + i * width, scores[i].data()));
    if (single != hidden || scores.back() != logits) throw std::runtime_error("single steps differ from token prefill");
    std::array<float, 4097> actual{};
    for (int count = 2; count <= n; ++count) {
        check(drama3_prefill_embeddings(h, rows.data(), count, batch.data(), actual.data()));
        if (!std::equal(batch.begin(), batch.begin() + count * width, single.begin()) || actual != scores[count - 1])
            throw std::runtime_error("prefill differs from single steps at length " + std::to_string(count));
        if (count == n) continue;
        check(drama3_step(h, rows.data() + count * width, batch.data() + count * width, actual.data()));
        if (!std::equal(batch.begin() + count * width, batch.begin() + (count + 1) * width, single.begin() + count * width) ||
            actual != scores[count])
            throw std::runtime_error("continuation differs after prefix of length " + std::to_string(count));
    }
}

// Inputs and outputs are ordered only by the caller's stream. The five cached steps have no host wait.
void cuda_rows(Drama3Session* h, const std::vector<float>& rows, const std::vector<float>& hidden,
               const std::array<float, 4097>& logits, bool use_default) {
    struct Buffers {
        cudaStream_t stream = nullptr;
        float* p = nullptr;
        ~Buffers() {
            if (p) cudaFree(p);
            if (stream) cudaStreamDestroy(stream);
        }
    } b;
    if (!use_default) gpu(cudaStreamCreateWithFlags(&b.stream, cudaStreamNonBlocking));
    const auto stream = b.stream;
    const auto bytes = rows.size() * sizeof(float);
    gpu(cudaMalloc(&b.p, 2 * bytes + sizeof logits));
    auto* out = b.p + rows.size();
    auto* scores = out + hidden.size();
    if (!drama3_prefill_embeddings_cuda(h, rows.data(), 1, out, scores, stream))
        throw std::runtime_error("accepted a host embedding as a CUDA buffer");
    gpu(cudaMemcpyAsync(b.p, rows.data(), bytes, cudaMemcpyHostToDevice, stream));
    const int prefix = use_default ? n : n - 5;
    check(drama3_prefill_embeddings_cuda(h, b.p, prefix, out, scores, stream));
    for (int i = prefix; i < n; ++i)
        check(drama3_step_cuda(h, b.p + i * width, out + i * width, scores, stream));
    std::vector<float> cached(hidden.size());
    std::array<float, 4097> actual{};
    gpu(cudaMemcpyAsync(cached.data(), out, bytes, cudaMemcpyDeviceToHost, stream));
    gpu(cudaMemcpyAsync(actual.data(), scores, sizeof actual, cudaMemcpyDeviceToHost, stream));
    gpu(cudaStreamSynchronize(stream));
    if (hidden != cached || logits != actual) throw std::runtime_error("CUDA feedback differs from the token prompt");
    if (stream) {
        // Alternate caller streams, with no host synchronization between graph replays.
        check(drama3_prefill_embeddings_cuda(h, b.p, prefix, out, scores, stream));
        for (int i = prefix; i < n; ++i)
            check(drama3_step_cuda(h, b.p + i * width, out + i * width, scores, (n - i) % 2 ? stream : nullptr));
        gpu(cudaMemcpyAsync(cached.data(), out, bytes, cudaMemcpyDeviceToHost, stream));
        gpu(cudaMemcpyAsync(actual.data(), scores, sizeof actual, cudaMemcpyDeviceToHost, stream));
        gpu(cudaStreamSynchronize(stream));
        if (hidden != cached || logits != actual) throw std::runtime_error("changing CUDA streams changed feedback");
    }
    int reused = -1;
    if (!drama3_prefill_cached_cuda(h, b.p, n, n, out, scores, stream, &reused))
        throw std::runtime_error("accepted a prefix without a suffix");
    for (int expect : {0, 8, 8}) {
        gpu(cudaMemsetAsync(out, 0, bytes + sizeof logits, stream));
        check(drama3_prefill_cached_cuda(h, b.p, n, 8, out, scores, stream, &reused));
        gpu(cudaMemcpy(cached.data(), out, bytes, cudaMemcpyDeviceToHost));
        gpu(cudaMemcpy(actual.data(), scores, sizeof actual, cudaMemcpyDeviceToHost));
        if (reused != expect || cached != hidden || actual != logits)
            throw std::runtime_error("prefix restore changed hidden rows or scores");
    }
    gpu(cudaMemcpyAsync(b.p, rows.data() + width, width * sizeof(float), cudaMemcpyHostToDevice, stream));
    check(drama3_prefill_cached_cuda(h, b.p, n, 8, out, scores, stream, &reused));
    if (reused) throw std::runtime_error("changed prefix got a stale checkpoint");
    check(drama3_prefill_embeddings_cuda(h, b.p, n, out, scores, stream));
    check(drama3_prefill_cached_cuda(h, b.p, n, 8, out, scores, stream, &reused));
    if (reused) throw std::runtime_error("fresh prefill did not invalidate the checkpoint");
}

// Exercise the Q8 tower at the actual projection widths. Check a small sample of
// output rows in double precision and compare the overlapping lanes across widths.
void check_tower(int k, int nr, bool normalize, bool gate, bool residual) {
    constexpr int max_batch = 16;
    const int rows = gate ? 2 * nr : nr;
    std::mt19937 rand(42);
    auto value = [&]() { return (int(rand() % 2001) - 1000) * .001f; };
    std::vector<float> input(k * max_batch), rms(k), add(nr * max_batch), outputs(nr * max_batch), ref;
    std::vector<int8_t> w((size_t) rows * k);
    std::vector<uint16_t> scales(w.size() / 128);
    for (auto& v : w) v = (int8_t) (int(rand() % 256) - 128);
    for (auto& v : scales) v = __half_as_ushort(__float2half_rn((rand() % 1024 + 1) * .000001f));
    for (auto& v : input) v = value();
    for (auto& v : rms) v = value();
    for (auto& v : add) v = value();
    std::vector<std::unique_ptr<void, decltype(&cudaFree)>> buffers;
    const auto upload = [&]<typename T>(const std::vector<T>& v) {
        T* p = nullptr;
        gpu(cudaMalloc(&p, v.size() * sizeof(T)));
        buffers.emplace_back(p, &cudaFree);
        gpu(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
        return p;
    };
    const auto* dx = upload(input);
    const auto* dr = upload(add);
    const auto* dw = upload(w);
    const auto* ds = upload(scales);
    const auto* dn = normalize ? upload(rms) : nullptr;
    auto* tmp = upload(input);
    auto* dy = upload(outputs);
    Drama3ProjectionLane lanes[max_batch]{};
    for (int j = 0; j < max_batch; ++j) lanes[j] = {dx + j * k, residual ? dr + j * nr : nullptr, dy + j * nr};
    constexpr float eps = 1e-6f;
    for (int batch : {16, 12, 8, 4, 2}) {
        gpu(cudaMemset(dy, 0xff, outputs.size() * sizeof(float)));
        gpu((cudaError_t) drama3_project_q8_cuda(dw, ds, dn, lanes, tmp, batch, nr, k, gate, eps, nullptr));
        gpu(cudaMemcpy(outputs.data(), dy, batch * nr * sizeof(float), cudaMemcpyDeviceToHost));
        if (ref.empty()) ref = outputs;
        else if (!std::equal(outputs.begin(), outputs.begin() + batch * nr, ref.begin()))
            throw std::runtime_error("Q8 tower product depends on batch width");
    }
    double peak = 0., error = 0.;
    for (int j = 0; j < max_batch; ++j) {
        const auto* x = input.data() + j * k;
        double ss = 0.;
        for (int i = 0; i < k; ++i) ss += (double) x[i] * x[i];
        const double inv = 1. / std::sqrt(ss / k + eps);
        const auto dot = [&](int r) {
            double sum = 0.;
            for (int i = 0; i < k; ++i) {
                const auto at = r * k + i;
                const double s = __half2float(__ushort_as_half(scales[at / 128]));
                sum += w[at] * s * x[i] * (normalize ? inv * rms[i] : 1.);
            }
            return sum;
        };
        for (int r = 0; r < nr; r += 47) {
            const auto v = dot(r);
            const auto expected = gate ? v * dot(nr + r) / (1. + std::exp(-v)) : v + (residual ? add[j * nr + r] : 0.);
            const float actual = ref[j * nr + r];
            if (!std::isfinite(actual)) throw std::runtime_error("nonfinite Q8 tower output");
            peak = std::max(peak, std::abs(expected));
            error = std::max(error, std::abs(expected - actual));
        }
    }
    std::printf("Q8 %d x %d vs double: max abs %.7g, relative to peak %.7g\n", rows, k, error, error / peak);
    if (!(error < 1.e-5 * peak)) throw std::runtime_error("Q8 tower product differs from double");
}

using Handle = std::unique_ptr<Drama3Session, decltype(&drama3_close)>;

void check_batches(Handle& serial, const char* path, const std::vector<float>& rows, bool int4) {
    constexpr int lanes = 16, steps = 3, common = 8, labels = 4097;
    // Deliberately different prompt lengths, private suffixes and feedback, same reference.
    struct Fixture {
        int prompt;
        std::vector<float> input, hidden;
        std::array<std::array<float, labels>, steps + 1> scores;
    };
    std::vector<Fixture> cases(lanes);
    for (int i = 0; i < lanes; ++i) {
        auto& f = cases[i];
        f.prompt = n - steps - i % (n - steps - common);
        f.input = rows;
        f.hidden.resize(rows.size());
        std::rotate(f.input.begin() + common * width, f.input.begin() + (common + i) * width, f.input.end());
        check(drama3_prefill_embeddings(serial.get(), f.input.data(), f.prompt, f.hidden.data(), f.scores[0].data()));
        for (int j = 0; j < steps; ++j) {
            const int at = (f.prompt + j) * width;
            check(drama3_step(serial.get(), f.input.data() + at, f.hidden.data() + at, f.scores[j + 1].data()));
        }
    }
    serial.reset();
    for (int count : {2, 4, 8, 12, 16}) {
        if (count > 8 && !int4) break;
        Handle h(drama3_open_many(path, n, 0, count), drama3_close);
        if (!h) throw std::runtime_error(drama3_error());
        struct Device {
            float* buf = nullptr;
            cudaStream_t stream = nullptr;
            ~Device() { if (buf) cudaFree(buf); if (stream) cudaStreamDestroy(stream); }
        } d;
        gpu(cudaStreamCreateWithFlags(&d.stream, cudaStreamNonBlocking));
        auto st = d.stream;
        const size_t elements = rows.size();
        gpu(cudaMalloc(&d.buf, (2 * elements + count * labels) * sizeof(float)));
        auto* x = d.buf;
        auto* y = x + elements;
        auto* z = y + elements;
        std::vector<float> out(elements), scores(count * labels);
        const auto step = [&] { return drama3_step_many(h.get(), x, y, z, st); };
        if (!step() || !drama3_step_cuda(h.get(), x, y, z, st) ||
            !drama3_prefill_lane(h.get(), count, x, common, y, z, st))
            throw std::runtime_error("invalid batch access succeeded");
        for (int pass = 0; pass < 2; ++pass) {
            const auto fixture = [&](int i) -> const Fixture& { return cases[pass ? count - 1 - i : i]; };
            for (int i = 0; i < count; ++i) {
                const auto& f = fixture(i);
                const size_t bytes = f.prompt * width * sizeof(float);
                gpu(cudaMemcpyAsync(x, f.input.data(), bytes, cudaMemcpyHostToDevice, st));
                if (pass == 0) {
                    int reused = -1;
                    check(drama3_prefill_lane_cached(h.get(), i, x, f.prompt, common, y, z, st, &reused));
                    if (reused != (i ? common : 0)) throw std::runtime_error("incorrect lane prefix reuse");
                    if (i == 0 && !step()) throw std::runtime_error("accepted a partial batch");
                } else {
                    check(drama3_prefill_lane(h.get(), i, x, f.prompt, y, z, st));
                }
                gpu(cudaMemcpyAsync(out.data(), y, bytes, cudaMemcpyDeviceToHost, st));
                gpu(cudaMemcpyAsync(scores.data(), z, labels * sizeof(float), cudaMemcpyDeviceToHost, st));
                gpu(cudaStreamSynchronize(st));
                if (!std::equal(out.begin(), out.begin() + f.prompt * width, f.hidden.begin()) ||
                    !std::equal(scores.begin(), scores.begin() + labels, f.scores[0].begin()))
                    throw std::runtime_error("lane prefill differs from serial");
            }
            const auto selected = [&](const int* idx, int size) { return drama3_step_selected(h.get(), idx, size, x, y, z, st); };
            int bad[] = {0, 0};
            if (!selected(bad, 2) || !selected(nullptr, 2) || !selected(bad, 0) || !selected(bad, count + 1))
                throw std::runtime_error("accepted invalid speech lanes");
            bad[1] = count;
            if (!selected(bad, 2)) throw std::runtime_error("accepted out-of-range speech lane");
            for (int j = 0; j < steps; ++j) {
                if (pass && j == 1) {   // a lane that starts a new sequence between steps leaves the others as they were
                    const auto& f = fixture(0);
                    const int rows_read = f.prompt + j;
                    gpu(cudaMemcpyAsync(x, f.input.data(), rows_read * width * sizeof(float), cudaMemcpyHostToDevice, st));
                    check(drama3_prefill_lane(h.get(), 0, x, rows_read, y, z, st));
                }
                // Split the middle step into disjoint sets, then into single lanes, and resume the original batch.
                const int groups = j != 1 ? 1 : pass ? count : count >= 4 ? 2 : 1;
                for (int part = 0; part < groups; ++part) {
                    int idx[lanes], size = 0;
                    for (int i = part; i < count; i += groups) {
                        idx[size] = groups == 1 ? i : count - 1 - i;
                        const auto& f = fixture(idx[size]);
                        gpu(cudaMemcpyAsync(x + size * width, f.input.data() + (f.prompt + j) * width,
                                            width * sizeof(float), cudaMemcpyHostToDevice, st));
                        ++size;
                    }
                    check(groups == 1 ? step() : selected(idx, size));
                    gpu(cudaMemcpyAsync(out.data(), y, size * width * sizeof(float), cudaMemcpyDeviceToHost, st));
                    gpu(cudaMemcpyAsync(scores.data(), z, size * labels * sizeof(float), cudaMemcpyDeviceToHost, st));
                    gpu(cudaStreamSynchronize(st));
                    for (int i = 0; i < size; ++i) {
                        const auto& f = fixture(idx[i]);
                        if (!std::equal(out.begin() + i * width, out.begin() + (i + 1) * width,
                                        f.hidden.begin() + (f.prompt + j) * width) ||
                            !std::equal(scores.begin() + i * labels, scores.begin() + (i + 1) * labels, f.scores[j + 1].begin()))
                            throw std::runtime_error("batched hidden state or scores differ from serial");
                    }
                }
            }
            if (!step()) throw std::runtime_error("batch stepped beyond one lane's context");
        }
        std::printf("ok: %d lanes match serial prompts, continuations and scores before and after slot reuse\n", count);
    }
}

std::vector<float> embeddings(const char* path, bool& int4) {
    basalt::core::ModelFile f;
    std::string err;
    if (!f.open(path, err) || !f.load_meta(err) || !f.register_gguf_view(err)) throw std::runtime_error(err);
    const basalt::GgufFile gg(path);
    const auto* format = gg.get("qwen35moe.expert_weight_format");
    int4 = format && format->s == "INT4_G128";
    const auto* w = gg.find("token_embd.weight");
    if (!w || w->type != 30) throw std::runtime_error("missing BF16 token embedding");
    const basalt::core::FileRange file(path);
    std::vector<float> rows;
    for (const auto id : ids) {
        uint16_t row[width];
        const auto offset = gg.data_start() + w->offset + (uint64_t) id * sizeof row;
        if (!basalt::core::read_range_at(file, offset, row, sizeof row, err)) throw std::runtime_error(err);
        for (const uint16_t v : row) rows.push_back(std::bit_cast<float>((uint32_t) v << 16));
    }
    return rows;
}
}  // namespace

int main(int argc, char** argv) try {
    const char* path = argc > 1 ? argv[1] : std::getenv("BASALT_DRAMA3_PACK");
    if (!path || !*path) {
        std::puts("skip: pass a Drama 3 pack or set BASALT_DRAMA3_PACK");
        return 77;
    }
    check_tower(4096, 2048, false, false, false);
    check_tower(2048, 9216, true, false, false);
    check_tower(4096, 2048, false, false, true);
    check_tower(2048, 6144, true, true, false);
    check_tower(6144, 2048, false, false, true);
    check_tower(2048, 4096, true, false, false);
    bool int4 = false;
    auto rows = embeddings(path, int4);
    Handle h(drama3_open(path, n, 0), drama3_close);
    if (!h) throw std::runtime_error(drama3_error());
    std::vector<float> hidden(n * width), cached(n * width);
    std::array<float, 4097> logits{}, scores{};
    if (!drama3_step(h.get(), rows.data(), cached.data(), scores.data()))
        throw std::runtime_error("accepted a step before prefill");
    const int32_t invalid = -1;
    if (!drama3_prefill(h.get(), &invalid, 1, cached.data(), scores.data()))
        throw std::runtime_error("accepted an invalid token");
    std::vector<uint32_t> uses(40 * 256), before(uses.size());
    check(drama3_expert_uses(h.get(), before.data(), (int) before.size()));
    check(drama3_prefill(h.get(), ids, n, hidden.data(), logits.data()));
    const auto check_uses = [&](uint32_t rows_read) {
        check(drama3_expert_uses(h.get(), uses.data(), (int) uses.size()));
        for (int il = 0; il < 40; ++il) {
            uint32_t chosen = 0;
            for (int e = il * 256; e < (il + 1) * 256; ++e) chosen += uses[e] - before[e];
            if (chosen != 8 * rows_read) throw std::runtime_error("a layer's expert counters differ from eight choices a row");
        }
    };
    check_uses(n);
    if (!drama3_expert_bytes(h.get())) throw std::runtime_error("the experts take no memory");
    if (!drama3_expert_uses(h.get(), uses.data(), 256)) throw std::runtime_error("accepted a wrong number of counters");
    uint64_t placed = 0, total = 0;
    drama3_load_progress(&placed, &total);
    if (!total || placed != total) throw std::runtime_error("a finished load reports other progress than its total");
    const auto top = std::max_element(logits.begin(), logits.end()) - logits.begin();
    if (top != 1 + 250147 - 248099) throw std::runtime_error("first semantic prediction differs from the CPU fixture");
    constexpr int prefix = n - 5;
    check(drama3_prefill_embeddings(h.get(), rows.data(), prefix, cached.data(), scores.data()));
    for (int i = prefix; i < n; ++i)
        check(drama3_step(h.get(), rows.data() + i * width, cached.data() + i * width, scores.data()));
    if (hidden != cached || logits != scores) throw std::runtime_error("cached feedback differs from the token prompt");
    check_uses(2 * n);      // the prefix, then single steps
    if (!drama3_step(h.get(), rows.data(), cached.data(), scores.data()))
        throw std::runtime_error("accepted a step beyond the context");
    check_prefixes(h.get(), rows, hidden, logits);
    cuda_rows(h.get(), rows, hidden, logits, false);
    cuda_rows(h.get(), rows, hidden, logits, true);
    const float original = rows[0];
    rows[0] = std::numeric_limits<float>::quiet_NaN();
    if (!drama3_prefill_embeddings(h.get(), rows.data(), 1, cached.data(), scores.data()))
        throw std::runtime_error("accepted a non-finite embedding");
    rows[0] = original;
    check_batches(h, path, rows, int4);
    std::printf("ok: %d prefixes, continuations and %zu scores, token 250147, host and both CUDA streams agree\n", n, scores.size());
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "Drama 3 session: %s\n", e.what());
    return 1;
}

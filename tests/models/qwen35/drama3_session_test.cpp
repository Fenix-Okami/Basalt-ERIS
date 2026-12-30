// Compare a whole sequence of token IDs with an embedded prefix and cached feedback steps.
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/models/qwen35/drama3.h"
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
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

std::vector<float> embeddings(const char* path) {
    basalt::core::ModelFile f;
    std::string err;
    if (!f.open(path, err) || !f.load_meta(err) || !f.register_gguf_view(err)) throw std::runtime_error(err);
    const basalt::GgufFile gg(path);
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
    auto rows = embeddings(path);
    using Handle = std::unique_ptr<Drama3Session, decltype(&drama3_close)>;
    Handle h(drama3_open(path, n, 0), drama3_close);
    if (!h) throw std::runtime_error(drama3_error());
    std::vector<float> hidden(n * width), cached(n * width);
    std::array<float, 4097> logits{}, scores{};
    if (!drama3_step(h.get(), rows.data(), cached.data(), scores.data()))
        throw std::runtime_error("accepted a step before prefill");
    const int32_t invalid = -1;
    if (!drama3_prefill(h.get(), &invalid, 1, cached.data(), scores.data()))
        throw std::runtime_error("accepted an invalid token");
    check(drama3_prefill(h.get(), ids, n, hidden.data(), logits.data()));
    const auto top = std::max_element(logits.begin(), logits.end()) - logits.begin();
    if (top != 1 + 250147 - 248099) throw std::runtime_error("first semantic prediction differs from the CPU fixture");
    constexpr int prefix = n - 5;
    check(drama3_prefill_embeddings(h.get(), rows.data(), prefix, cached.data(), scores.data()));
    for (int i = prefix; i < n; ++i)
        check(drama3_step(h.get(), rows.data() + i * width, cached.data() + i * width, scores.data()));
    if (hidden != cached || logits != scores) throw std::runtime_error("cached feedback differs from the token prompt");
    if (!drama3_step(h.get(), rows.data(), cached.data(), scores.data()))
        throw std::runtime_error("accepted a step beyond the context");
    check_prefixes(h.get(), rows, hidden, logits);
    cuda_rows(h.get(), rows, hidden, logits, false);
    cuda_rows(h.get(), rows, hidden, logits, true);
    rows[0] = std::numeric_limits<float>::quiet_NaN();
    if (!drama3_prefill_embeddings(h.get(), rows.data(), 1, cached.data(), scores.data()))
        throw std::runtime_error("accepted a non-finite embedding");
    std::printf("ok: %d prefixes, continuations and %zu scores, token 250147, host and both CUDA streams agree\n", n, scores.size());
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "Drama 3 session: %s\n", e.what());
    return 1;
}

// The Drama 3 semantic-token and embedding boundary. Audio modules live in the caller.
#include "basalt/models/qwen35/drama3.h"
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/cuda_cc.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/dense/model.hpp"
#include "models/qwen35/adapter.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {
constexpr int kHidden = 2048, kVocab = 252288, kEos = 248046, kStart = 248099, kCodes = 4096;
// The final 8192 rows include EOS and all semantic codes, with the full head's FP8 reduction order.
constexpr int kRows = 8192, kFirst = kVocab - kRows;
static_assert(kFirst <= kEos && kStart + kCodes <= kVocab);

thread_local char last_error[1024];

template<class Fn> int checked(Fn run) {
    last_error[0] = 0;
    try {
        run();
        return 0;
    } catch (const std::exception& e) {
        std::snprintf(last_error, sizeof last_error, "%s", e.what());
    } catch (...) {
        std::snprintf(last_error, sizeof last_error, "unknown Drama 3 error");
    }
    return -1;
}

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void check(const basalt::model::Result& r) {
    require(r.ok(), r.message.c_str());
}

void check_device(int device) {
    int current = -1;
    require(cudaGetDevice(&current) == cudaSuccess && current == device, "cannot select CUDA device");
}

bool finite_rows(const float* p, size_t n) {
    return std::all_of(p, p + n, [](float v) { return std::isfinite(v); });
}

void check_cuda_io(int device, void* stream, const float* rows, float* hidden, float* scores) {
    const auto caller = static_cast<cudaStream_t>(stream);
    cudaStreamCaptureStatus status{};
    require(cudaStreamIsCapturing(caller, &status) == cudaSuccess && status == cudaStreamCaptureStatusNone,
            "use a CUDA stream outside graph capture");
#if CUDART_VERSION >= 12080
    int ordinal = -1;
    require(!caller || (cudaStreamGetDevice(caller, &ordinal) == cudaSuccess && ordinal == device),
            "use a stream on the session's CUDA device");
#endif
    const auto local = [&](const float* p) {
        cudaPointerAttributes a{};
        return cudaPointerGetAttributes(&a, p) == cudaSuccess && a.type == cudaMemoryTypeDevice && a.device == device;
    };
    require(local(rows) && local(hidden) && local(scores), "expected device buffers on the session's CUDA device");
}
}  // namespace

struct Drama3Session {
    basalt::model::Started started;
    int device = 0, context = 0, pos = 0;
    // The fixed KV cache is append-only beyond this prefix. Only the recurrent state
    // and hidden rows need a snapshot. Keep them in system RAM on a full card.
    std::vector<float> prefix_rows, prefix_hidden;
    std::vector<uint8_t> checkpoint;
};

extern "C" const char* drama3_error(void) { return last_error; }

extern "C" Drama3Session* drama3_open(const char* pack, int context, int device) {
    using namespace basalt;
    Drama3Session* result = nullptr;
    checked([&] {
        require(pack && *pack && context > 0 && device >= 0, "expected a pack path, positive context and CUDA ordinal");
        core::ModelFile f;
        std::string err;
        if (!f.open(pack, err) || !f.load_meta(err) || !f.register_gguf_view(err)) throw std::runtime_error(err);
        const core::Json* fish = f.meta().get("fish_omni");
        const auto id = [&](const char* name) {
            const auto* value = fish ? fish->get(name) : nullptr;
            return value ? value->i64() : -1;
        };
        require(fish && fish->get("backbone_only") && fish->get("backbone_only")->b &&
                id("eos_token_id") == kEos && id("semantic_start_token_id") == kStart &&
                id("semantic_end_token_id") == kStart + kCodes - 1, "expected a Drama 3 backbone pack");
        const auto adapter = models::qwen35::make_moe_adapter(kRows);
        const GgufFile gg(pack);
        if (auto why = adapter->validate(gg); !why.empty()) throw std::runtime_error(why);
        const auto d = adapter->describe(gg);
        require(d.arch == adapter->arch() && d.n_embd == kHidden && d.n_vocab == kVocab && d.n_layers == 40,
                "unexpected Drama 3 backbone geometry");
        require(context <= d.context_length, "context exceeds the pack's trained length");
        cudaDeviceProp prop{};
        auto e = cudaGetDeviceProperties(&prop, device);
        require(e == cudaSuccess, cudaGetErrorString(e));
        require(core::cuda_cc_is_ours(prop.major, prop.minor), "CUDA device does not match this build");
        const core::OnDevice on(device);
        check_device(device);
        auto session = std::make_unique<Drama3Session>();
        session->device = device;
        session->context = context;
        model::LoadRequest req;
        req.paths = {pack};
        req.max_context = context;
        req.kv = "fp16";
        req.kv_resident = context;  // one fixed cache, no prompt-chunk workspace
        check(adapter->start(req, session->started));
        check(session->started.sessions.front()->prepare());
        result = session.release();
    });
    return result;
}

namespace {
int forward(Drama3Session* h, const int32_t* ids, const float* rows, int n, bool reset, float* hidden, float* scores,
            bool device = false, void* stream = nullptr) {
    return checked([&] {
        require(h && (ids || rows) && n > 0 && hidden && scores, "missing session, input rows or output buffers");
        const int pos = reset ? 0 : h->pos;
        require(reset || pos > 0, "prefill before the first step");
        require(n <= h->context - pos, "sequence exceeds the context");
        const basalt::core::OnDevice on(h->device);
        check_device(h->device);
        if (device) check_cuda_io(h->device, stream, rows, hidden, scores);
        else if (rows) require(finite_rows(rows, (size_t) n * kHidden), "non-finite input embedding");
        basalt::dense::FeatureRows batch;
        batch.pos = pos;
        batch.count = n;
        batch.tokens = ids;
        batch.embeddings = rows;
        batch.hidden = hidden;
        batch.logits[0] = {kEos - kFirst, 1, scores};
        batch.logits[1] = {kStart - kFirst, kCodes, scores + 1};
        batch.device = device;
        batch.stream = stream;
        if (reset) h->prefix_rows.clear();
        h->pos = 0;  // a failed forward requires a fresh prefill
        check(basalt::dense::decode_features(*h->started.sessions.front(), batch));
        if (!device) {
            require(finite_rows(hidden, (size_t) n * kHidden), "non-finite backbone hidden row");
            require(finite_rows(scores, kCodes + 1), "non-finite backbone scores");
        }
        h->pos = pos + n;
    });
}
}  // namespace

extern "C" int drama3_prefill(Drama3Session* h, const int32_t* ids, int n, float* hidden, float* scores) {
    return forward(h, ids, nullptr, n, true, hidden, scores);
}
extern "C" int drama3_prefill_embeddings(Drama3Session* h, const float* rows, int n, float* hidden, float* scores) {
    return forward(h, nullptr, rows, n, true, hidden, scores);
}
extern "C" int drama3_step(Drama3Session* h, const float* row, float* hidden, float* scores) {
    return forward(h, nullptr, row, 1, false, hidden, scores);
}
extern "C" int drama3_prefill_embeddings_cuda(Drama3Session* h, const float* rows, int n, float* hidden,
                                                float* scores, void* stream) {
    return forward(h, nullptr, rows, n, true, hidden, scores, true, stream);
}
extern "C" int drama3_step_cuda(Drama3Session* h, const float* row, float* hidden, float* scores, void* stream) {
    return forward(h, nullptr, row, 1, false, hidden, scores, true, stream);
}
extern "C" int drama3_prefill_cached_cuda(Drama3Session* h, const float* rows, int n, int prefix,
                                          float* hidden, float* scores, void* stream, int* reused) {
    return checked([&] {
        require(h && reused && prefix > 0 && prefix < n && n <= h->context, "invalid prefix or context");
        const basalt::core::OnDevice on(h->device);
        check_device(h->device);
        check_cuda_io(h->device, stream, rows, hidden, scores);
        const auto caller = static_cast<cudaStream_t>(stream);
        const auto copy = [&](void* dst, const void* src, size_t bytes, cudaMemcpyKind kind) {
            require(cudaMemcpyAsync(dst, src, bytes, kind, caller) == cudaSuccess &&
                    cudaStreamSynchronize(caller) == cudaSuccess, "prefix transfer failed");
        };
        const size_t count = (size_t) prefix * kHidden, bytes = count * sizeof(float);
        std::vector<float> key(count);
        copy(key.data(), rows, bytes, cudaMemcpyDeviceToHost);
        const bool hit = h->prefix_rows.size() == count && !std::memcmp(key.data(), h->prefix_rows.data(), bytes);
        *reused = 0;
        h->prefix_rows.clear();
        h->pos = 0;
        auto& session = *h->started.sessions.front();
        basalt::core::RunningState state;
        std::string err;
        if (hit) {
            check(session.running_state(prefix, false, state));
            require(h->checkpoint.size() == state.bytes(), "prefix state size changed");
            if (!basalt::core::running_copy_in(state, h->checkpoint.data(), err)) throw std::runtime_error(err);
            check(session.running_restored(prefix, h->checkpoint.data()));
            copy(hidden, h->prefix_hidden.data(), bytes, cudaMemcpyHostToDevice);
            h->pos = prefix;
        } else {
            if (forward(h, nullptr, rows, prefix, true, hidden, scores, true, stream))
                throw std::runtime_error(last_error);
            check(session.running_state(prefix, true, state));
            h->checkpoint.resize(state.bytes());
            std::copy(state.head.begin(), state.head.end(), h->checkpoint.begin());
            if (!basalt::core::running_copy_out(state, h->checkpoint.data(), err)) throw std::runtime_error(err);
            h->prefix_hidden.resize(count);
            copy(h->prefix_hidden.data(), hidden, bytes, cudaMemcpyDeviceToHost);
        }
        if (forward(h, nullptr, rows + count, n - prefix, false, hidden + count, scores, true, stream))
            throw std::runtime_error(last_error);
        require(cudaStreamSynchronize(caller) == cudaSuccess, "prefix continuation failed");
        h->prefix_rows = std::move(key);
        *reused = hit ? prefix : 0;
    });
}
extern "C" void drama3_close(Drama3Session* h) {
    if (!h) return;
    const basalt::core::OnDevice on(h->device);
    delete h;
}

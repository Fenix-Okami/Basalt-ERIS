// src/dense/forward.cpp - a decode window of the dense stack: its commit, its layers' body, and its launch as a graph.
#include "forward_ops.hpp"
#include "session_internal.hpp"

namespace basalt::dense {

static void write_window(Model& m, SessionState& st, int n, cudaStream_t s, bool conv_only) {
    const Geometry& g = m.g;
    const int C = g.conv_channels();
    if (m.n_gdn == 0 || n <= 0) return;
    if (!m.o.decode_only) cudaMemcpyAsync(st.n_keep, &n, sizeof(int32_t), cudaMemcpyHostToDevice, s);
    kernels::GdnCommitLayers a;
    a.state = st.gdn;
    const WindowScratch& b = m.ws;
    a.h = b.rec_h + (size_t) st.rec_row * C;
    a.qkv = b.rec_qkv + (size_t) st.rec_row * C;
    a.gate = b.rec_gate + (size_t) st.rec_row * g.gdn_v_heads;
    a.beta = b.rec_beta + (size_t) st.rec_row * g.gdn_v_heads;
    a.state_stride = st.gdn_floats;
    a.h_stride = (size_t) m.rows * C;
    a.gb_stride = (size_t) m.rows * g.gdn_v_heads;
    a.C = C;
    a.h_k = g.gdn_k_heads;
    a.h_v = g.gdn_v_heads;
    a.n_layers = m.n_gdn;
    a.n_keep = m.o.decode_only ? b.iota + n : st.n_keep;
    a.conv_only = conv_only ? 1 : 0;
    kernels::gdn_commit_layers(a, s, 64, n);
}

void commit_window(Model& m, SessionState& st, int n, cudaStream_t s, bool conv_only) {
    if (m.n_gdn == 0 || n <= 0) return;
    write_window(m, st, n, s, conv_only);
    if (m.commit_n < m.commit_ev.size()) cudaEventRecord(m.commit_ev[m.commit_n++], s);
    else cudaStreamSynchronize(s);   // (more commits than events between two windows: this one lands before the next)
}

namespace {

// The window's work on the device, all of it from device inputs (tokens, positions, rows, first cell), so it can be
// captured once per row count and replayed at any position.
void window_body(Model& m, SessionState& st, int T, int64_t pos, const kernels::DraftTree* tree, bool features) {
    const Geometry& g = m.g;
    const Weights& w = m.wd;
    WindowScratch& b = m.ws;
    const cudaStream_t s = st.stream;
    const int H = g.n_embd;
    kernels::PdlScope pdl(true);   // the window gemm and its packs start early: their weights are read meanwhile
    if (m.lb == 0 && !features) embed_rows(m, b.tok, T, s);
    window_layers(m, T, st.dacc, [&](int il) {
        const Layer& L = w.layers[(size_t) il];
        if (L.kind == Mixer::Gdn) {
            win_gdn(m, st, L, m.gdn_index[(size_t) il], T, s, tree ? tree->parent : nullptr);
        } else {
            const int ai = m.attn_index[(size_t) il];
            win_attn(m, L, st.kc[(size_t) ai], st.vc[(size_t) ai], T, pos, s, st.kq[(size_t) ai], st.far_kv[(size_t) ai],
                     tree ? tree->mask : nullptr);
        }
        win_ffn(m, L, T, s);
    }, s);
    if (m.lb > 0) return;   // the second card of a split has no head
    if (features) {
        if (inline_feature_state(m, T)) write_window(m, st, 1, s, true);
        // The caller can vary the set of output rows without recapturing the layers.
        wg::norm_pack(b.x, w.out_norm, g.eps, H, T, b.xq, b.xn, s);
        return;
    }
    const bool need_xn = st.hid != nullptr || !on_wg(w.head.type);
    prod(m, w.head, wnorm(m, b.x, w.out_norm, need_xn ? b.xn : nullptr, w.head.type, H, T, g.eps, s), st.logits, T, s);
    if (st.hid) cudaMemcpyAsync(st.hid, b.xn, (size_t) T * H * sizeof(float), cudaMemcpyDeviceToDevice, s);   // the drafter's
}

}  // namespace

namespace {

// One card's window: its inputs uploaded, then its graph for T rows (the first window of T rows runs as launched, then is
// captured for the next ones).  `tokens` null: the card takes its rows from the other (a split's second card).
bool launch_window(Model& m, SessionState& st, const int32_t* tokens, int T, int64_t pos, const int32_t* pos3,
                   std::string& err, const kernels::DraftTree* tree, const FeatureRows* rows = nullptr, cudaStream_t replay = nullptr) {
    WindowScratch& b = m.ws;
    const cudaStream_t s = replay ? replay : st.stream;
    auto cuda_fail = [&](const char* what, cudaError_t e) {
        err = std::string(what) + ": " + cudaGetErrorString(e);
        (void) cudaGetLastError();
        return false;
    };
    if (m.ws_done) cudaStreamWaitEvent(s, m.ws_done, 0);
    rec_wait(m, s);
    if (rows) {
        // The fixed graph reads positions and length from the same buffers for every window.
        kernels::MappedSegs segs{};
        segs.add(b.bounds, b.iota, 1);
        segs.add(b.bounds + 1, b.iota + T, 1);
        segs.add(b.pos0, b.iota + pos, 1);
        segs.add(b.pos0 + 1, b.iota, 1);
        segs.add(b.pos, b.feature_pos + 3 * pos, 3 * T);
        kernels::copy_i32_segs_from_mapped(segs, s);
    } else {
        const int32_t bounds[2] = {0, T}, first[2] = {(int32_t) pos, 0};
        cudaMemcpyAsync(b.bounds, bounds, sizeof bounds, cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(b.pos0, first, sizeof first, cudaMemcpyHostToDevice, s);
    }
    if (tokens) cudaMemcpyAsync(b.tok, tokens, (size_t) T * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    if (!rows) cudaMemcpyAsync(b.pos, pos3, (size_t) T * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    if (rows) {
        if (tokens) embed_rows(m, b.tok, T, s);
        else {
            const float* embedding = rows->embeddings + (pos - rows->pos) * m.g.n_embd;
            const int64_t values = (int64_t) T * m.g.n_embd;
            if (!rows->device) {
                const auto e = cudaMemcpyAsync(b.tmp, embedding, values * sizeof(float), cudaMemcpyHostToDevice, s);
                if (e != cudaSuccess) return cuda_fail("dense embedding", e);
                embedding = b.tmp;
            }
            kernels::to_bf16(embedding, b.x, values, s);
        }
    }
    // a one-row window writes the other state buffer (st.alt_ready); the graph is the one of the buffer in use
    st.alt_ready = kOneRowAlt && T == 1 && st.gdn_alt != nullptr;
    st.rec_row = 0;   // a lone window's GDN rows from the window scratch's first row
    // Feature sessions run only feature windows. Token sessions run only token windows.
    cudaGraphExec_t& wg = (tree ? st.tree_wg : st.wg)[st.gdn != st.gdn_first ? 1 : 0][T];
    if (wg) {
        if (const cudaError_t e = core::window_sync::timed_graph_launch(wg, s); e != cudaSuccess) return cuda_fail("dense window graph", e);
        return cuda_ok("dense window", err);
    }
    // The first window of T rows runs as launched, then is captured for the next ones.  A layer split's window waits on the
    // other card's inside its graph: it is captured first and only its graph runs, so no kernel loads lazily (which waits for
    // the card to idle) while a wait holds the card.
    const bool split = m.hand != nullptr;
    if (!split) {
        window_body(m, st, T, pos, tree, rows != nullptr);
        if (!cuda_ok("dense window", err)) return false;
        // A prompt can have one short tail. Only retain graphs for full windows and single steps.
        if (rows && T > 1 && T != m.rows) return true;
    }
    cudaGraph_t graph = nullptr;
    if (const cudaError_t e = cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed); e != cudaSuccess)
        return cuda_fail("dense window capture", e);
    window_body(m, st, T, pos, tree, rows != nullptr);
    const cudaError_t ec = cudaStreamEndCapture(s, &graph);
    const cudaError_t ei = ec == cudaSuccess ? cudaGraphInstantiate(&wg, graph, 0) : ec;
    if (ei != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        wg = nullptr;
        return cuda_fail("dense window capture", ei);
    }
    cudaGraphDestroy(graph);
    if (split) {
        if (const cudaError_t e = core::window_sync::timed_graph_launch(wg, s); e != cudaSuccess) return cuda_fail("dense window graph", e);
    }
    return cuda_ok("dense window", err);
}

}  // namespace

bool forward_window(Model& m, SessionState& st, const int32_t* tokens, int T, int64_t pos, const int32_t* pos3,
                    std::string& err, const kernels::DraftTree* tree) {
    if (m.split) {   // the later cards' graphs first: each waits for the residual from the card before it
        lower_flags(*m.hand);
        if (m.split_model->hand != nullptr && m.split_model->hand != m.hand) lower_flags(*m.split_model->hand);
        const core::OnDevice on(m.split_dev);
        if (!forward_window(*m.split_model, *st.peer, nullptr, T, pos, pos3, err, tree)) return false;
    }
    return launch_window(m, st, tokens, T, pos, pos3, err, tree);
}

model::Result Session::features(const FeatureRows& rows) {
    if (!m_.o.decode_only || m_.split || drafter_ || block_ || m_.wd.head.type != kTypeF8)
        return fail("feature rows require a dedicated single-card decoder with an FP8 head");
    if ((rows.tokens == nullptr) == (rows.embeddings == nullptr) || !rows.hidden || (rows.device && rows.tokens) ||
        rows.count < 1 || rows.pos < 0 || rows.pos > m_.o.max_context - rows.count)
        return fail("invalid feature rows");
    if (rows.tokens && !std::all_of(rows.tokens, rows.tokens + rows.count, [&](int32_t t) {
            return t >= 0 && t < m_.o.input_tokens;
        })) return fail("token outside the vocabulary");
    for (const auto& s : rows.logits)
        if (s.first < 0 || s.count < 0 || s.first > g_.n_vocab - s.count || (s.count && !s.dest))
            return fail("invalid feature output range");
    if (auto r = kv_back(rows.pos + rows.count); !r.ok()) return r;
    const auto caller = static_cast<cudaStream_t>(rows.stream);
    const auto owner = st_.stream;
    // A captured continuation can run on the caller stream. Keep the
    // session stream ordered even if the caller changes streams next time.
    const bool direct = rows.device && caller && inline_feature_state(m_, rows.count) &&
                        committed_ == 1 && rows.pos == pend_pos_ + 1 && st_.wg[0][1] && !commit_pending_;
    const auto stream = direct ? caller : owner;
    const auto kind = rows.device ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost;
    const auto peer = direct ? owner : caller;
    // The dedicated decoder can use the prompt events to order the two streams.
    if (rows.device && (cudaEventRecord(m_.pre_in, peer) != cudaSuccess ||
                        cudaStreamWaitEvent(stream, m_.pre_in, 0) != cudaSuccess))
        return fail("could not wait for feature inputs");
    struct DrainOnError {
        cudaStream_t stream;
        ~DrainOnError() { if (stream) cudaStreamSynchronize(stream); }
    } drain{stream};
    std::string err;
    const size_t H = g_.n_embd;
    for (int i = 0; i < rows.count;) {
        const int T = std::min(m_.rows, rows.count - i);
        const auto pos = rows.pos + i;
        if (auto r = settle(pos); !r.ok()) return r;
        const auto* token = rows.tokens ? rows.tokens + i : nullptr;
        if (!launch_window(m_, st_, token, T, pos, nullptr, err, nullptr, &rows, direct ? caller : nullptr))
            return fail(err);
        if (auto e = cudaMemcpyAsync(rows.hidden + i * H, m_.ws.xn, T * H * sizeof(float), kind, stream); e != cudaSuccess)
            return fail(std::string("dense feature hidden: ") + cudaGetErrorString(e));
        // A single feature row is always kept. The split recurrence and its
        // convolution history are already complete on the feature stream.
        if (inline_feature_state(m_, T)) committed_ = 1;
        pend_pos_ = pos;
        pend_T_ = T;
        if (cells_valid_ == pos) cells_valid_ += T;
        i += T;
    }
    if (rows.logits[0].count || rows.logits[1].count) {
        // norm_pack leaves contiguous BF16 rows. Only the final one needs a vocabulary projection.
        const auto* last = static_cast<const uint16_t*>(m_.ws.xq) + (pend_T_ - 1) * H;
        prod(m_, m_.wd.head, last, st_.logits, 1, stream);
        if (!cuda_ok("dense feature head", err)) return fail(err);
        for (const auto& s : rows.logits) {
            if (!s.count) continue;
            if (auto e = cudaMemcpyAsync(s.dest, st_.logits + s.first, s.count * sizeof(float), kind, stream); e != cudaSuccess)
                return fail(std::string("dense feature scores: ") + cudaGetErrorString(e));
        }
    }
    if (rows.device) {
        if (cudaEventRecord(m_.pre_out, stream) != cudaSuccess || cudaStreamWaitEvent(peer, m_.pre_out, 0) != cudaSuccess)
            return fail("could not signal feature outputs");
    } else if (auto e = core::window_sync::host_sync(stream); e != cudaSuccess)
        return fail(std::string("dense feature output: ") + cudaGetErrorString(e));
    drain.stream = nullptr;
    return {};
}

model::Result decode_features(model::ModelSession& session, const FeatureRows& rows) {
    auto* dense = dynamic_cast<Session*>(&session);
    return dense ? dense->features(rows) : fail("feature rows require a dense session");
}

model::Result read_expert_uses(model::ModelSession& session, uint32_t* counts, size_t n) {
    auto* dense = dynamic_cast<Session*>(&session);
    if (!dense || !counts) return fail("expert counters require a dense session");
    const auto& layers = dense->m_.w.layers;
    if (layers.empty() || !layers[0].expert_uses || n != layers.size() * dense->m_.g.moe_experts)
        return fail("no expert counters of this size");
    if (auto e = cudaMemcpy(counts, layers[0].expert_uses, n * sizeof *counts, cudaMemcpyDeviceToHost); e != cudaSuccess)
        return fail(std::string("expert counters: ") + cudaGetErrorString(e));
    return {};
}

uint64_t expert_bytes(const model::ModelSession& session) {
    const Model& m = dynamic_cast<const Session&>(session).m_;
    const auto& g = m.g;
    return (uint64_t) kernels::moe::blob_bytes(g.n_embd, g.moe_ff, g.moe_type) * g.moe_experts * m.w.layers.size();
}

model::Result step_feature_batch(model::ModelSession* const* sessions, int count, const int* pos, const FeatureRows& rows) {
    if (!sessions || !pos || count < 2 || count > kFeatureLanes || rows.count != count || rows.tokens || !rows.device || !rows.embeddings || !rows.hidden)
        return fail("invalid feature batch");
    Session* lead = dynamic_cast<Session*>(sessions[0]);
    if (!lead || !lead->m_.o.decode_only || lead->m_.o.sessions < count) return fail("incompatible feature sessions");
    Model& m = lead->m_;
    BatchSeg segs[kFeatureLanes]{};
    int32_t pos3[kFeatureLanes * 3]{};
    for (int i = 0; i < count; ++i) {
        Session* t = dynamic_cast<Session*>(sessions[i]);
        for (int j = 0; j < i; ++j)
            if (sessions[i] == sessions[j]) return fail("duplicate feature session");
        if (!t || &t->m_ != &m || t->pend_T_ || pos[i] < 1 || pos[i] >= m.o.max_context || t->cells_valid_ != pos[i])
            return fail("unsettled session or position outside the feature context");
        segs[i] = {&t->st_, 1, pos[i]};
        pos3[3 * i] = pos3[3 * i + 1] = pos3[3 * i + 2] = pos[i];
    }
    size_t stride = 0;
    for (const auto& range : rows.logits) {
        if (!range.dest || range.first < 0 || range.count <= 0 || range.first > m.g.n_vocab - range.count)
            return fail("invalid feature output range");
        stride += range.count;
    }
    const cudaStream_t s = lead->st_.stream, caller = static_cast<cudaStream_t>(rows.stream);
    if (cudaEventRecord(m.pre_in, caller) != cudaSuccess || cudaStreamWaitEvent(s, m.pre_in, 0) != cudaSuccess)
        return fail("feature inputs unavailable");
    const size_t values = (size_t) count * m.g.n_embd;
    kernels::to_bf16(rows.embeddings, m.ws.x, values, s);
    std::string err;
    if (!forward_batch(m, segs, count, nullptr, pos3, err)) {
        cudaStreamSynchronize(s);
        return fail(err);
    }
    for (int i = 0; i < count; ++i) {
        // The batched GDN kernel writes the recurrence in place. Keep each row's own convolution history.
        commit_window(m, *segs[i].st, 1, s, true);
        segs[i].st->state_written = false;
        static_cast<Session*>(sessions[i])->cells_valid_ = pos[i] + 1;
    }
    if (cudaMemcpyAsync(rows.hidden, m.ws.xn, values * sizeof(float), cudaMemcpyDeviceToDevice, s) != cudaSuccess)
        return fail("feature batch hidden row copy failed");
    for (const auto& range : rows.logits)
        if (cudaMemcpy2DAsync(range.dest, stride * sizeof(float), m.ws.hl + range.first, m.g.n_vocab * sizeof(float),
                              range.count * sizeof(float), count, cudaMemcpyDeviceToDevice, s) != cudaSuccess)
            return fail("feature batch scores copy failed");
    if (cudaEventRecord(m.pre_out, s) != cudaSuccess || cudaStreamWaitEvent(caller, m.pre_out, 0) != cudaSuccess)
        return fail("feature batch output unavailable");
    return {};
}

}  // namespace basalt::dense

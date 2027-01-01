// C interface to the Drama 3 text backbone. One caller at a time per session.
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Drama3Session Drama3Session;

// UTF-8 pack path, context in rows and CUDA device ordinal. Null on failure.
Drama3Session* drama3_open(const char* pack, int context, int device);
void drama3_close(Drama3Session* session);
// Thread-local, valid until the next open, prefill or step on this thread.
const char* drama3_error(void);
// The bytes that the running open has placed and their total, from any thread. Both 0 before it knows the total.
void drama3_load_progress(uint64_t* done, uint64_t* total);
// How often the router chose each expert since the open: n must be 40 layers x 256 experts, in host memory.
// Call it between steps, from the thread that makes them. It waits for no queued work.
int drama3_expert_uses(Drama3Session* session, uint32_t* counts, int n);
// The VRAM that the experts take.
uint64_t drama3_expert_bytes(const Drama3Session* session);

// Fixed-width CUDA batches share the backbone weights. Open 2..8 independent sessions or up to 16 for INT4.
// Prefill each lane (0-based) with 1..context-1 rows before stepping. Inputs and outputs
// follow the device and stream contract below. Lane prefill is synchronous.
// Each step reads [count,2048] and writes [count,2048] and [count,4097] in lane order.
// All lanes advance, including completed ones. Refill all lanes for a new batch.
// Use one caller stream for the lifetime of a batch. Single-session calls reject batches.
Drama3Session* drama3_open_many(const char* pack, int context, int device, int count);
int drama3_prefill_lane(Drama3Session* session, int lane, const float* rows, int n,
                        float* hidden, float* scores, void* stream);
// Reuse an exact input prefix across slots. The destination gets independent KV and
// recurrent state. As in drama3_prefill_cached_cuda, reused receives prefix or zero.
int drama3_prefill_lane_cached(Drama3Session* session, int lane, const float* rows, int n, int prefix,
                               float* hidden, float* scores, void* stream, int* reused);
int drama3_step_many(Drama3Session* session, const float* rows, float* hidden, float* scores, void* stream);
// To drain a batch, advance only the listed lanes. Pass 2..count distinct zero-based
// indices in host memory. Device input and output rows are packed in that order.
// The remaining lanes keep their current positions, KV cells and recurrent states.
int drama3_step_selected(Drama3Session* session, const int* indices, int n, const float* rows,
                         float* hidden, float* scores, void* stream);

// Optional CUDA graph node for the caller's speech tower. lanes is a host array of
// batch entries (2, 4, 8, 12 or 16). All pointed-to arrays are contiguous on the current device
// with 16-byte alignment. Each lane supplies x[k], optional residual[n] and y[n].
// weights is signed Q8 [n,k] with one FP16 scale per 128 columns. gate=1 expects
// [2*n,k] gate and up weights and returns SwiGLU without a residual. n is 1..12288,
// k is 2048, 4096 or 6144. For RMSNorm supply norm[2048], tmp[batch,2048] and eps.
// Capturable on stream. Returns a CUDA status directly, with zero meaning queued.
typedef struct Drama3ProjectionLane {
    const float* x;
    const float* residual;
    float* y;
} Drama3ProjectionLane;
int drama3_project_q8_cuda(const int8_t* weights, const uint16_t* scale_bits, const float* norm,
                           const Drama3ProjectionLane* lanes, float* tmp, int batch, int n, int k,
                           int gate, float eps, void* stream);

// These three calls use contiguous host arrays. Return zero on success. Each prefill starts a
// new sequence. Hidden is [n, 2048] after final normalization. Scores are the last row's
// 4097 raw logits in the order EOS, semantic 0 through semantic 4095.
int drama3_prefill(Drama3Session* session, const int32_t* ids, int n, float* hidden, float* scores);
int drama3_prefill_embeddings(Drama3Session* session, const float* rows, int n, float* hidden, float* scores);
// Consume one complete 2048-value embedding including audio feedback. Hidden is one row.
int drama3_step(Drama3Session* session, const float* embedding, float* hidden, float* scores);

// Same shapes in contiguous CUDA device memory, ordered asynchronously on the caller's cudaStream_t
// (null selects the default stream). Use finite FP32 values on the session's device, outside capture.
// Zero means queued. Keep buffers live through the stream dependency and check asynchronous errors
// on that stream. No host readback or finite-value checks are performed on device buffers.
int drama3_prefill_embeddings_cuda(Drama3Session* session, const float* rows, int n, float* hidden,
                                   float* scores, void* stream);
// A synchronous prefill with one reusable reference, 0 < prefix < n. Input rows are compared
// byte for byte. The host integer receives the number of rows reused (zero on a miss).
// A regular prefill invalidates the reference. No generated frames are cached.
int drama3_prefill_cached_cuda(Drama3Session* session, const float* rows, int n, int prefix,
                               float* hidden, float* scores, void* stream, int* reused);
int drama3_step_cuda(Drama3Session* session, const float* embedding, float* hidden, float* scores, void* stream);

#ifdef __cplusplus
}
#endif

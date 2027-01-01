# Drama 3 speech backbone

The experimental `basalt-drama3` shared library runs the Fish Audio Drama 3 language backbone
and semantic output head on one GPU. A calling application supplies Fish's tokenizer, codebook
decoder and waveform codec. Register this pack as speech only. Keep it out of community chat benchmarks.
The shape lookup in `src/models/registry_table.cpp` identifies these dimensions as Qwen3.6-35B-A3B.
The pack's own `fish_omni.backbone_only` flag distinguishes it.

## Convert

Use the [Fish Audio release](https://huggingface.co/fishaudio/drama-3/tree/9718202c34c295af2c12a665b715f2669797a2c3)
with its 15 safetensors shards, configuration, tokenizer files and license in one directory.
The converter reads the checkpoint directly on the CPU. The dry run checks tensor descriptions,
model geometry and tokenizer IDs. It does not quantize the experts or create a pack.

```sh
python tools/convert/convert.py --checkpoint drama-3 --dry-run
python tools/convert/convert.py --checkpoint drama-3 --out Drama-3-Backbone-NVFP4.basalt --workers 8
```

The NVFP4 file is about 19.8 GiB. Retain the original checkpoint for the codebook decoder,
tokenizer and codec. The Qwen MoE loader places all routed experts on one GPU.

### Grouped INT4 checkpoints

The converter also accepts a `fish_omni` checkpoint with `quant_method` set to `drama3-int4`.
Supply the complete shard set, index, configuration and tokenizer. Use the corresponding
Fish release for any missing license material. Keep the source model for the speech client.

```sh
python tools/convert/convert.py --checkpoint drama-3-int4 --dry-run
python tools/convert/convert.py --checkpoint drama-3-int4 --out Drama-3-Backbone-INT4-G128.basalt --workers 6
```

This layout stores symmetric offset-8 INT4 codes and an FP16 scale for each consecutive
128 input channels. Expert matrices have `qweight` and `scales`. The seven attention and
DeltaNet projection types also need constant `qzeros` of 8 and consecutive `g_idx` groups.
The converter transposes the packed words, moves each DeltaNet value head with its scales,
and preserves the codes and scales without rounding.

A type 47 (`INT4_G128`) row holds 66 bytes per group, the 64 code bytes low nibble first
followed by the little-endian FP16 scale. Each expert is gate, up and down in order, with
no tail or padding. The pack uses `qwen35moe.expert_weight_format` to select the 1,622,016-byte
stride. The 10,240 experts take 15.47 GiB and the whole backbone about 17.73 GiB on disk.
The dense INT4 projections use BF16 inputs. For windows divisible by four, each warp shares
one unpacked weight across four prompt rows. Other sizes use one row per warp. The per-row
FP32 accumulation order stays the same.

Multi-row windows group the selected experts. A single row goes directly from the router's
top eight slots to the gate/up and down products. Each warp uses separate tensor-core row
groups for the four partial sums and adds them in the same order as the grouped product.
Both paths use FP16 expert activations and FP32 accumulation. The shared experts, embedding
and output head follow the standard backbone conversion.

For single-row INT4 feature steps the split recurrence stores each layer's updated state
in place. The CUDA graph rotates the convolution history once. The expert products load
adjacent bytes in pairs and exchange them between lanes before the same half-precision
multiply. Routing keeps the softmax and reduction order, including ties and zero weights.
Chat, drafting and the chunked chat prefill path do not support this format.

## Build

Use the [Basalt build prerequisites](../building.md). From a configured compiler shell, choose a
separate build folder and enable the shared library. The normal build leaves this target off.

```sh
cmake -S . -B build-drama3 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DBASALT_MODELS=qwen35moe -DBASALT_BUILD_DRAMA3=ON -DBUILD_TESTING=ON -DBASALT_PYTHON_ENV=OFF
cmake --build build-drama3 --parallel 12 --target basalt-drama3 qwen35_drama3_pack_test qwen35_drama3_session_test int4_g128_parity
```

The Ninja build produces `build-drama3/basalt-drama3.dll` on Windows or
`build-drama3/libbasalt-drama3.so` on Linux. Point the client at that file or copy it to the client's
native library directory after closing its previous session. If using the local `eris` preset in
an x64 Visual Studio developer shell, replace `-S . -B build-drama3 -G Ninja` with
`--preset eris -B build-drama3` in the configure command to select the local toolkit.

## Reused components

The converter dispatches `fish_omni` to `checkpoint_drama3.DramaPlan`, derived from the
[Qwen3.6 MoE converter](qwen36-35b-a3b.md). The existing `qwen35moe` adapter reads the hybrid
stack of 30 Gated DeltaNet layers and 10 full-attention layers. All 32 rotary pairs use the
sequence position. The router selects 8 of 256 experts per layer alongside the shared expert.

The original FP8 input uses separate gate, up and down matrices with one FP32 scale per 128 × 128 block
of FP8 weights. The existing checkpoint reader dequantizes these blocks before the NVFP4
packer rounds them. The NVFP4 loader expects a 1,769,616-byte stride per expert including
scales and padding. NVFP4 describes the stored experts. The pack keeps BF16 embeddings,
Q8_0 projections and the full 252,288-row FP8 output head with per-row scales.

Prompt windows have eight rows, or sixteen for INT4 batches above eight lanes. As in the
[drama-rs engine](https://github.com/apiplant/drama-rs/blob/3dd8d74dc23c5d361820dbf690a74ae44b9a13d2/src/engine.rs#L361-L380),
each window passes its attention cache and recurrent state to the next. Basalt uses its existing
W4A16 expert path, the pack's projection format and a fixed FP16 KV cache. Each window returns all normalized
rows. Only the last prompt row enters the FP8 head. Full windows and one-row decode steps replay
separate CUDA graphs. A shorter final group of two or more rows runs without retaining another graph.

The speech session can rearrange Q8 blocks into decode planes in place, omit the grouped
prompt workspace and size scratch for the selected window. Ordinary chat sessions retain
both weight layouts and the full head. The speech session keeps the full input embedding vocabulary
but loads only the final 8192 FP8 output rows and their scales. That size preserves the full head's
reduction order. The client sees only the 4097 requested scores.

## Speech pipeline

The [C interface](../../include/basalt/models/qwen35/drama3.h) accepts contiguous arrays. Serialize
access to each handle. Calls with host arrays finish synchronously.

1. Call `drama3_open(pack, context, device)` with the UTF-8 path, room for the entire prompt and
   generated frames, and a CUDA ordinal. A null result indicates failure.
2. Start a sequence with `drama3_prefill` on `n` int32 token IDs or `drama3_prefill_embeddings` on
   float32 rows of shape `[n, 2048]`. For reference speech the caller composes the audio and text
   embeddings. Both functions clear the previous sequence and return `[n, 2048]` float32 hidden
   states after final normalization, plus the last row's raw float32 scores.
3. Score element zero is EOS (248046). Elements 1 through 4096 are the contiguous semantic IDs
   248099 through 252194. The caller samples a token, predicts the remaining codebooks, and
   supplies one complete 2048-value float32 embedding to `drama3_step`. Each step returns one
   normalized hidden row and the next score vector. Stop at EOS or the chosen frame limit.
4. Check each prefill and step for a nonzero return. Read `drama3_error()` on the calling thread
   before the next operation. Always release the handle with `drama3_close`.

### CUDA buffers

Use `drama3_prefill_embeddings_cuda` and `drama3_step_cuda` for the same FP32 shapes entirely in
CUDA memory. Pass device pointers for all floats and append the caller's `cudaStream_t` as a
`void*` argument. Null selects the default stream. Use the same CUDA device as the session.
For PyTorch, use contiguous tensors' `data_ptr()` and `torch.cuda.current_stream().cuda_stream`.
The input must be finite. The device path skips host readback and finite-value validation.

Zero indicates that the work was queued. CUDA events order the decoder after preceding work on the
caller stream and its outputs before subsequent work on that stream. Keep the arrays alive through
the dependency. Check asynchronous errors when synchronizing the caller stream. The session advances
its position on the CPU and replays its own CUDA graph. Call the backbone outside graph capture.
An external codebook graph can replay between calls on the same stream. A captured
one-row INT4 continuation can replay on a non-default caller stream. Events keep
the session ordered across caller stream changes. The first call still captures on
the session stream.

The caller decodes the sequence of audio codes into a waveform. The library does not load the
audio modules, run a server, or start a text drafter. See [Fish's model](https://github.com/fishaudio/fish-speech/blob/0f8a12e8a651062fdee9c33a894bdccd3a8513f1/fish_speech/models/text2semantic/fish_omni/model.py)
for feedback composition.

### Independent speech batches

Use the native library directly for offline batches. The speech server batches separate requests
[by itself](#serve-alongside-chat). A batch advances one audio frame per lane in a single backbone pass.
The sessions share weights, with separate attention caches, convolution history and
Gated DeltaNet state. Allocate context for the longest prompt plus the maximum number
of rounds, including any read-ahead after EOS.

1. Open 2 to 8 lanes with `drama3_open_many`, or up to 16 for INT4. For one sequence use
   `drama3_open`. Serialize calls on one CUDA stream per handle.
2. Call `drama3_prefill_lane` with each zero-based lane and its embedded prompt. The
   output shapes match the CUDA prefill above. For a common reference use
   `drama3_prefill_lane_cached` instead. A matching prefix copies the attention
   cells to the destination lane and restores the running state. Each prompt must
   leave at least one row available. Lane prefill finishes before returning.
3. Maintain independent codebook caches, RNG counters, repetition histories and stop
   positions. Replay the caller's codebook graph and pass contiguous FP32 embeddings
   shaped `[lanes, 2048]` to `drama3_step_many`. It fills hidden rows of the same
   shape and `[lanes, 4097]` scores in the same order.
4. To skip completed lanes, call `drama3_step_selected` with a host array of two or more
   distinct lane indices. Pack inputs in that order and map outputs back to the same lanes.
   Other lanes retain their state. With one unfinished lane, keep a second lane with room
   for more steps. Discard frames from each lane's first EOS onward. Prefill all lanes
   before the next group and release the handle with `drama3_close`.

For 2, 4, 8, 12 or 16 rows, capture `drama3_project_q8_cuda` in the caller's codebook
graph. It shares Q8 weights across up to eight rows at a time. The caller owns the weights,
workspace and audio state. See the [batch client guide](drama3-batches.md) for an example.

### Reusing a reference

For a series with a saved voice, call `drama3_prefill_cached_cuda` with the complete prompt,
the length of its fixed reference prefix and a host pointer to an integer for the reused row count.
End the prefix at a multiple of eight within the reference, leaving at least one suffix row.
This keeps the same causal window boundaries as a full prefill. The call synchronizes before
returning. Continue with `drama3_step_cuda` as usual.

One session retains a single reference. It compares the complete embedded prefix byte for byte,
keeps its attention rows in the fixed device cache, and checkpoints the recurrent state and
hidden rows in host memory. The suffix and all output frames run again. A different prefix
replaces the checkpoint. A regular prefill invalidates it. Unloading frees it.

## Serve alongside chat

Build the shared library above. The speech worker, `src/models/qwen35/drama3_worker.py`, runs in a Python of its own, which
has PyTorch and the packages of Fish's runtime. Basalt manages its lifetime, queue and GPU admission. The worker owns the
tokenizer, speech tower, backbone session and waveform codec. The server has no dependency on their Python packages.

1. Add the backbone as a model entry with its own alias and `speech` set to true in the
   [v2 configuration](../configuration/index.md). Select GPU 0. Omit chat engine flags on that
   entry. Use a lazy server with `max-loaded-models` set to one to share the device with chat.
2. Place the operator-owned `basalt-speech.json` beside the engine executable. The required file
   paths are `python` (worker interpreter), `worker` (speech entry point), `pack` (the same
   backbone), `library` (backbone shared library), `tower`, `codec` (weights) and `bridge`
   (codec shared library). The runtime's `batched-audio` library stands beside `library`. Relative paths resolve from the manifest directory. Optional fields
   are `cuda` (toolkit directory), `context` (64 to 4096 rows, default 4096), `batch_size`
   (requests spoken at once: 2, 4, 8, 12 or 16, default 8), `runtime` (the folder of the worker's
   Python modules, default the worker's own), `voices` (alias to saved voice file) and `voice_folder`
   (where voices saved over HTTP go, default `saved-voices` beside the manifest). To serve two quantizations with the same embedding table,
   prompt settings, tower and codec, list the other backbone paths in `additional_packs`
   in the manifest. Each must be beside `pack` and registered as its own speech model.
   Confirm the shared weights match before using the same directory. Only install trusted runtimes. Keep machine paths and voices local.
3. Check `GET /v1/models` for the entry with audio output. It advertises the accepted voice
   names and formats. Send `POST /v1/audio/speech` with a nonempty `input`, as to OpenAI's API. `model` is the entry's alias,
   and without it the speech model answers. Each request has its own optional `voice`, `instructions` (how to say it, up to
   200 characters), `seed`, `max_frames` and `response_format` (`mp3`, `wav`, `flac` or `pcm`). `voice` is a name or
   `{"id": name}`, or a list of them, whose first is `<|speaker:0|>` in the text, the next `<|speaker:1|>` and so on. Without
   one the model speaks in a voice of its own. Only normal speed is supported. Requests that arrive while others
   speak join them in a free lane. The rest wait in order.
4. MP3, WAV and FLAC return the finished file, sample rate, seed, frame count and stop reason.
   Check `X-Audio-End` for `length` on a truncated take. PCM streams mono signed 16-bit
   little-endian samples at 44,100 Hz and ends when the connection closes. The most recent
   speech timings appear under `speech.last` in `GET /v1/status` while speech is selected.
5. Send a normal chat request naming a language model to swap. Use `POST /v1/unload` with
   the speech alias to release the device or set an idle timeout. A request whose client leaves frees its lane, and the others go on.

### Saved voices

A voice is a recording of one person and its exact words, under a name. The console's [Voices page](../console.md#the-voices-page)
adds, plays and deletes them, as do these routes. They take the server's API key.

| Request | What it does |
|---|---|
| `GET /v1/audio/voices` | Lists the voices. Those of the manifest have `built_in` set, and can't be played or deleted. |
| `POST /v1/audio/voices` | Saves one from `{"name", "text", "audio"}`, with the WAV, FLAC or MP3 file in base64. |
| `GET /v1/audio/voices/NAME/sample` | The recording, as WAV. |
| `DELETE /v1/audio/voices/NAME` | Deletes it. |

Saving needs Fish's `codec.pth` beside the pack. It runs on the CPU in a process of its own, so the card's model stays loaded.
Use only voices whose owner has agreed.

## Validate

Run the CPU fixture with `python tools/convert/test_checkpoint_drama3.py`. With
`BUILD_TESTING=ON` and the Qwen MoE adapter enabled, build `qwen35_drama3_pack_test` and
pass the pack path as its argument. CTest uses `BASALT_DRAMA3_PACK` and skips without a path.
This host check opens the pack and validates the adapter description, rotary layout, expert
stride, tensor count and semantic range. It does not start an inference session.

On an idle GPU, `int4_g128_parity` checks random projections and routed products against
double-precision CPU references. It checks projection widths from one to sixteen rows and
compares each direct expert intermediate and output with the grouped calculation. It checks
top-eight routing with tied and underflowed probabilities and compares single-row routing
and residuals with a two-row call. The timings replay CUDA graphs with rotating weights.
The eight-row expert test uses disjoint experts to measure memory traffic. Real prompts can
share experts across rows.
For each supported pack run `qwen35_drama3_session_test` with the pack path, or set `BASALT_DRAMA3_PACK`
and run `ctest --test-dir build-drama3 -R qwen35_drama3 --output-on-failure`. The session test
compares Q8 products with double precision and checks widths 2, 4 and 8 (also 12 and 16 for INT4) against serial
prompts and feedback, including different lengths, reference reuse, selected lanes, reversed slots and
context exhaustion. It checks the first semantic prediction, reset, context bounds, malformed inputs and five cached
steps against a full token-ID prompt. It also alternates between the default and
a nonblocking CUDA stream without host synchronization between steps.
Each embedded prefix of the 23-row fixture must produce the same hidden rows and final scores as
one-row decoding. A subsequent step checks the cache across both full and partial windows.

For a numerical comparison, use [Fish's prompt builder](https://github.com/fishaudio/fish-speech/blob/0f8a12e8a651062fdee9c33a894bdccd3a8513f1/fish_speech/models/text2semantic/fish_omni/generate.py)
and encode each segment separately. Compare the final hidden state and first-frame scores
for the 4,096 semantic IDs (248099 through 252194) plus EOS (248046). Comparing both sets
of weights in the same reference implementation isolates conversion error.

On an RTX 4090 at a 450 W power limit with 512 positions, the 23-token “Hello.” fixture and
the float32 CPU reference for the same pack both ranked 250147 first. All ten highest-scoring
IDs agreed as a set. The final hidden cosine was 0.999857 and the CPU-to-GPU KL divergence
was 0.000456 nats. All 23 hidden rows and all 4097 final scores matched exactly between the
token prompt and 18 embedded rows followed by five cached steps on the host and with CUDA buffers.
The measured increase in GPU memory from before loading to after prefill fell from 19,935 MiB to
19,226 MiB when using the smaller resident head and decode workspace. These were separate runs
of the one-row version on Windows with the same pack.

In an A-B-B-A check on an RTX 4090 at 450 W, the one-row and eight-row builds produced identical
FP32 bytes for a synthetic 302-row prompt and 128 fixed continuation embeddings. The comparison
covered all 430 hidden vectors and 129 score vectors. Average first prefill time after loading
fell from 1269 to 269 ms. The first 128 steps averaged 4.17 and 4.21 ms per step, respectively.
The eight-row build first captured its one-row graph during continuation. Warm steps averaged
4.18 ms for both builds. This check used a 1082-row context with all experts on the GPU.
Measure speech generation separately with the codebook decoder and codec loaded.

### Single-stream INT4 throughput

On one RTX 4090 at 450 W, eight EUV lithography paragraphs produced 198.391 s of audio
(4,272 frames in 4,288 steps). The G128 backbone, all experts, Q8 tower and codec ran on
that card. The embedding table stayed in pinned host memory. Each run used a fresh process,
one slot, 1,152 rows, seed 137 and one reference. The first paragraph filled the reference
cache and each subsequent paragraph reused 200 rows.

| Build and client | Backbone per step | Decode | Through final MP3 | Elapsed seconds per run |
|---|---:|---:|---:|---:|
| A · `d29397c9a` | 3.073 ms | 9.25× | 8.77× | 22.5529, 22.7040 |
| B · Updated library, same client | 2.586 ms | 10.22× | 9.65× | 20.5756, 20.5492 |
| C · Updated library and optimized client | 2.586 ms | 10.59× | 10.11× | 19.6109, 19.6177 |

Run order was A, B, C, C, B, A. Ratios divide audio duration by mean processing time.
Decode covers the frame loop. File timing starts at first prefill and ends after the last
320 kb/s MP3 write. It excludes loading, tokenization, warmup and HTTP. CUDA events measured
the backbone over the last 56 of 64 warmup steps. All 48 MP3s and all 48 code arrays matched
the serial controls byte for byte. These are offline results for this workload.

B needs only a library rebuild. C also requires these changes in the external speech client.
The Basalt server does not apply them automatically.

1. In a clean [drama-rs checkout](https://github.com/apiplant/drama-rs/tree/3dd8d74dc23c5d361820dbf690a74ae44b9a13d2),
   use `git apply` with the [top-32 sampler patch](drama3-top32.patch). Rebuild the client's
   audio library from `kernels/drama.cu` for `sm_89`. The patch uses warp reductions and
   retains index tie-breaking. All 4,224 sampled IDs and codes matched the original sampler.
2. Every four frames, enqueue a copy of the completed codes to pinned memory after the tower
   writes them. Record an event before queuing the last backbone step of that group. Wait on
   the event to check EOS and exclude it and all later rows from the codec input.
3. Decode the first four frames, then chunks of 16 and the final remainder in order. Feed PCM
   to one CPU encoder per utterance as chunks arrive. Flush once at EOS and wait for all
   writes before stopping the timer.

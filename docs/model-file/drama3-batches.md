# Drama 3 offline batch client

Build the [speech library](drama3.md#build) and use the [batch calls](drama3.md#independent-speech-batches)
on a single nonblocking CUDA stream. This interface belongs to the native library. The
[speech server](drama3.md#serve-alongside-chat) builds on it: separate requests share a batch.

## Drain a group

An INT4 handle can hold up to 16 independent sessions. Their weights are shared. Reserve
enough context for the prompt, output and any extra steps before the next EOS check.
Use one caller stream even when the first selected lane changes.

For example, after opening 16 lanes, suppose lanes 2, 6, 11 and 15 still need frames.
Run the tower for those four sessions and pack their embeddings in that order.

```cpp
const int live[] = {2, 6, 11, 15};
int rc = drama3_step_selected(handle, live, 4, embeddings, hidden, scores, stream);
```

Check `rc` before continuing. The indices are host integers. The three device buffers hold
contiguous FP32 rows of widths 2048, 2048 and 4097 respectively. Row zero now refers to
lane 2. Keep the same mapping for the next tower step. The backbone advances only the
listed sessions. An omitted session can resume later at its own position.

The example scheduler checks EOS every four frames. As the group drains it chooses the
smallest supported tower width that fits the remaining requests, from 2, 4, 8, 12 and 16.
If needed, keep previously active lanes as padding and discard everything from their first
EOS onward. Stop the entire group as soon as all lanes finish.

- Move the hidden and score rows into packed order before replaying the smaller graph.
  Keep each lane's tower KV, frame history, positions and sampling counters with that lane.
- Keep the graph and buffers alive until the stream has consumed them. Synchronize before
  reusing storage. Protect graph capture from concurrent codec synchronization.
- Capture `drama3_project_q8_cuda` for each tower projection. It splits 12 and 16 rows
  into 8 + 4 and 8 + 8 respectively to bound the register use per warp.

## Optional drama-rs tower integration

In [drama-rs at 3dd8d74d](https://github.com/apiplant/drama-rs/tree/3dd8d74dc23c5d361820dbf690a74ae44b9a13d2),
apply the [sampler patch](drama3-top32.patch) and then the [batch patch](drama3-batches.patch)
with `git apply`. Rebuild the external audio library for `sm_89` with cuRAND headers and
cuBLAS. Export `dr_wide_init` and `dr_wide` alongside the existing audio entry points.
These additions are independent of the Basalt shared library.

Call `dr_wide_init` once before capture. Use the patch's `WideLane` and `WideLayer`
layouts for the host pointer tables. Their pointers refer to device memory. For each
layer, set the lane's key and value pointers to that layer's cache and supply the
layer's shared weights. The client schedules the following operations in order.

1. Sample the semantic token with operation 0.
2. At each of 13 layers, use operation 1 to mix the inputs. Project the input and QKV,
   run operation 2 for RoPE and attention, then project the output, gate/up and down.
3. At layers 4 through 12, project the acoustic head and sample with operation 3.
4. Advance frame history with operation 4. Use operation 5 to form the next backbone
   embedding. Pass the codebook count to the embedding kernel at runtime to preserve
   the reference scale calculation.
5. Enqueue a pinned copy of each four-frame block before the last backbone step in the
   block. Wait for its event to inspect EOS. Decode one lane progressively and queue the
   others in completion order. Encode completed waveforms on CPU while generation continues.

## Validate

Run the [session test](drama3.md#validate) with the INT4 pack. It checks full steps,
two disjoint subsets in reversed order and resuming the original batch. Compare the
client's code arrays and encoded files with single-stream outputs using the same prompts,
reference, seed, codec chunk boundaries and encoder settings. Count only retained frames
in the audio duration. Include time spent creating smaller graphs and finishing all files.

## INT4 throughput on an RTX 4090

The native batch API caps INT4 at 16 sessions and NVFP4 at eight. The former
eight-session INT4 limit came from the session arrays and decode workspace.
Sixteen is the largest width tested on this 24 GiB card. The smaller of the two
final free-memory readings at 16 was 836 MiB. Longer prompts may need more space.

The table shows finished audio seconds per elapsed second and mean time to save
all 48 MP3s. The RTX 4090 power limit was 450 W. Both clients ran the same 24 EUV
paragraphs twice per trial with the same reference codes, seed 137 and 1,152-row
context. Each client ran widths 16, 12, 8, 8, 12, 16. Rates divide total audio by
total elapsed time across both trials at each width.

| Streams | Basalt-ERIS | vLLM-Omni | Basalt elapsed | vLLM-Omni elapsed |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 27.73× | 28.05× | 43.24 s | 43.01 s |
| 12 | 30.75× | 34.68× | 38.99 s | 34.75 s |
| 16 | 32.86× | 40.72× | 36.48 s | 29.55 s |

These are separate warm sessions. Timing excludes loading and warmup and ends
at the last 320 kb/s MP3 write. Basalt used the native offline client, reused a
200-row reference prefix and shrank batches as lanes finished. vLLM-Omni used
local HTTP under WSL. Scheduling, sampling and codec paths differ, so the results
describe these two pipelines. The 288 Basalt code arrays and their MP3s matched
the serial Basalt controls byte for byte. Output lengths varied between engines.

At 16 streams vLLM-Omni delivered 23.9% more audio per second. To investigate the
gap, profile the two eight-row Q8 launches, routed expert reads and idle time as
lanes finish. These measurements alone do not isolate the cause.

# Local inference on ERIS

[Overview](../README.md) · [Mistral precision](precision/mistral5.md#int8-prompt-products-on-ada) · [Building from source](building.md)

This fork targets interactive use of one Ada GPU on a shared Windows desktop. The first priority is reducing the time to an answer on real work, including edits to long conversations. The same change can help one model and hurt another. Kernel changes are scoped to the model that was tested.

The [adaptive MTP draft study](eris-mtp.md) covers runtime layer-28 draft LRU placement. The historical measurements below use the allocations described in each experiment.

## Test machine

| Component | ERIS |
|---|---|
| GPU | One NVIDIA GeForce RTX 4090, 24 GB VRAM, PCIe 4.0 ×16, 450 W power limit |
| CPU | AMD Ryzen 9 9950X3D, 16 cores and 32 threads |
| RAM | 192 GB across four 48 GB modules, configured at 4,200 MT/s |
| Model storage | Samsung 990 PRO 4 TB NVMe |
| Platform | Windows 11 Pro x64, WDDM, NVIDIA driver 621.47 |
| Build | Release, MSVC, Ninja, CUDA 13.0, compute capability 8.9 |

## Mistral 5 Nano Preview MXFP4

### Recommended configuration

Use the [ERIS model entry](configuration/eris-mistral5.json) with 262,144 positions, FP8 KV, a four-token verification window, dynamic vision and one slot on GPU 0. Leave CPU scheduling and the expert cache on automatic. This keeps long prompt matches available for structured output while the drafter adjusts to ordinary text.

The [256K benchmark report](eris-mistral5-256k.md) covers the dashboard, fresh CLI starts, memory traffic and draft-depth tests. The smaller contexts and fixed placements below describe individual experiments.

### What changed

- The prompt path uses block-scaled INT8 products and dense tiles sized for the request. The released expert weights remain MXFP4. A separate static library and distinct C++ types keep the original activation format for other model adapters.
- Single-card prompts can leave a checkpoint at 131,072 tokens. A late edit can reuse the prefix through that checkpoint. A change before it still forces a new read.
- Mistral measures how much local GPU memory other applications already occupy on Windows. Its expert tier can give back slots before a prompt when memory is tight. This can trade resident experts for desktop headroom.

The changes adapt work from [Basalt-4090](https://github.com/antoinewakim/Basalt-4090/tree/50a5f232a9fdfdd4e31e41c46045b65cc3fb27fe), including [the checkpoint interval](https://github.com/antoinewakim/Basalt-4090/commit/b640e583ee7d4f9a8cf8710771dab93f94748bf4), [memory accounting](https://github.com/antoinewakim/Basalt-4090/commit/36b1556b50359f92fef664df6b379e12c5ccde68) and [the three arithmetic changes](precision/mistral5.md#int8-prompt-products-on-ada).

### Settings and method

The control was Basalt-Ada at `771dd3bb196f2907790a8d5c889ffe604f25bed9`. The candidate combined the three changes above in an all-model build. Both used the same 262,144-token limit, FP8 KV, four-token verification window, dynamic vision, one request at a time, automatic workers (15 here) and the default 512 MiB desktop reserve. The 384 MiB trial in the earlier settings sweep bought too little speed to justify giving up the additional headroom.

Compare A → B → B → A in one session. Each letter starts a fresh engine. All timings below use the RTX 4090 at 450 W and exclude weight loading. The server used ordinary adaptive expert placement with the dashboard open. Each start ran the following requests in order.

1. A saved history-of-the-universe request with 9,757 input tokens, medium reasoning, seed 42, temperature 1, top-p 1, min-p 0.005 and a 32,768-token output ceiling. This measures ordinary work at a 256K setting.
2. A logo recognition task with dynamic vision.
3. An uncached observatory log containing a reference code, with 260,118 input tokens, temperature zero, low reasoning and a 1,536-token output ceiling.
4. Two revisions with a new filter in the last quarter and then near the midpoint. The expected answer changes each time.
5. A separate 260,125-token warehouse log with three amendment codes and quantities near the beginning, middle and end. The answer must contain the codes in order and the correct total.

### Live server results

| Run | Weight load, s | Universe output tokens | Universe tokens/s | First read, s | Late edit, s | Midpoint edit, s | Warehouse, s | Min free VRAM, MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A1 · control | 13.9 | 10,884 | 161.1 | 29.77 | 30.40 | 30.43 | 30.86 | 480 |
| B1 · combined | 13.3 | 8,367 | 168.8 | 27.17 | 14.70 | 27.71 | 27.65 | 973 |
| B2 · combined | 13.5 | 8,301 | 162.6 | 27.22 | 14.67 | 27.70 | 27.54 | 842 |
| A2 · control | 13.6 | 9,771 | 171.5 | 29.81 | 30.10 | 30.31 | 30.33 | 725 |

All 24 requests stopped naturally. Both builds recognized the word and color, retrieved the reference, returned the updated values for both edits and got the three codes and sum right. The universe answer had a topical check only. Output counts include reasoning. Timings in the four document columns are prompt processing times. Free VRAM is the minimum device-wide sample observed every 650 ms and can vary with desktop activity.

The combined build cut the first read from 29.79 to 27.19 seconds (8.7%) and the warehouse read from 30.59 to 27.59 seconds (9.8%). Both late edits reused exactly 131,072 tokens and took 14.68 seconds on average, down from 30.25 seconds (51.5%). Neither build reused tokens on the earlier edit, where the savings were 8.8%.

Universe generation averaged 166.3 tokens/s on A and 165.7 on B. Shorter sampled answers on B account for some of the wall-time difference. For the near-full essay, the four runs generated 808, 1,434, 1,222 and 1,458 tokens at 132.2, 148.2, 127.7 and 167.4 tokens/s. Those outputs differ enough to make a fixed replay important.

### Matched near-full replay

The same fixed input and continuation were replayed with `--diag-tier-vram 140` (4,060 initial expert copies, identical per-layer weights). Normal promotions continued after startup. The fixed pass covered 260,118 prompt tokens, 1,347 forced tokens and 674 windows at width two with scoring off. The follow-up pass generated four continuations of up to 640 tokens each from a shared 260,117-token prefix.

| Run | Read, s | Fixed ms/window | Natural tokens/s | Natural ms/window | Natural tokens/window |
|---|---:|---:|---:|---:|---:|
| A1 | 29.486 | 11.168 | 130.49 | 12.79 | 1.669 |
| B1 | 26.240 | 11.627 | 124.60 | 11.97 | 1.492 |
| B2 | 26.384 | 11.398 | 120.59 | 13.30 | 1.604 |
| A2 | 29.296 | 13.983 | 133.12 | 12.34 | 1.643 |

The read improvement repeated (29.39 → 26.31 seconds). The controls varied too much to claim a fixed decode improvement. The second control took 13.98 ms per fixed window while its CPU expert batches ran at 42.6 GB/s, down from 48.0 on the first control. That coincidence warrants caution about the mean.

At this lower placement, natural generation averaged 131.8 → 122.6 tokens/s (−7.0%). Its verification time per window was almost flat, 12.57 → 12.64 ms. The model emitted fewer tokens per window, 1.656 → 1.548. A separate sweep capped at 150 copies per layer yielded 141.6 → 139.8 tokens/s, but the actual starting slots differed (4,350 and 4,292). The deployment target is ordinary adaptive placement. The reason to use these changes is prompt latency and edit reuse. For repeated continuations from a filled context, the trade-off can be unfavorable.

### Standard benchmark with fixed placement

This diagnostic disables expert promotions. It holds 4,060 initial slots at 450 W and uses the benchmark's own warm-up and order. With only about 27% of conversation lookups hitting VRAM, the absolute rates here are lower than ordinary interactive speed. Each cell under a generation workload gives milliseconds per window and passes per second. Each long read consumed 260,122 actual tokens, zero reused.

| Run | Conversation ms / passes/s | Prose ms / passes/s | JSON ms / passes/s | Time to first token, s | Engine prefill tokens/s |
|---|---:|---:|---:|---:|---:|
| A1 | 22.57 / 44.30 | 20.95 / 47.74 | 95.15 / 10.51 | 29.26 | 9,017 |
| B1 | 22.68 / 44.10 | 20.55 / 48.66 | 95.52 / 10.47 | 26.29 | 10,055 |
| B2 | 25.45 / 39.29 | 21.14 / 47.30 | 98.43 / 10.16 | 26.30 | 10,050 |
| A2 | 23.02 / 43.44 | 20.47 / 48.84 | 95.10 / 10.52 | 29.38 | 8,982 |

```sh
basalt-bench --model Mistral-5-Nano-Preview-MXFP4.basalt -t conv,struct,prose -p 287442 --seed 42 --gpu 0 --spec 4 -o json -- --kv fp8 --max-context 262144 --vision --grammar on --expert-cache 4060 --diag-tier-frozen
```

The MXFP4 grouped product microbenchmark (768 × 4096, column-major, 28 experts × 320 rows) went from 437.3 µs at 128.9 TOP/s to 373.6 µs at 150.9 TOP/s. Nine test executables passed, including dense INT8, Mistral prompt expert parity and the unmodified Qwen4 arithmetic. Two returned skip codes for unsupported hardware. The [paired quality check](precision/mistral5.md#int8-prompt-products-on-ada) covers both the isolated arithmetic and the integrated build.

### Cold-start vision check

The ordinary workload sent text before the logo. A separate image-first check caught a shortfall when the desktop memory reading changed between lending expert slots and allocating image buffers. The encoder needed 873 MiB alongside the 512 MiB reserve, but the second reading gave 1,337 MiB. The release adds a [bounded retry for the image encoder](https://github.com/antoinewakim/Basalt-4090/commit/c6212e185a5fcba8a55020e8253de4769cb70090). It requests 128 MiB extra when possible, rechecks the free memory and keeps the full floor on ERIS. Two cold image-first starts and a follow-up image request then returned the correct word and color. A text recall request after the image also passed. No text kernel or text memory policy changed after the measurements.

### Interpreting the Basalt-4090 chart

The [chart](https://github.com/antoinewakim/Basalt-4090/blob/50a5f232a9fdfdd4e31e41c46045b65cc3fb27fe/README.md#speed) lists 225, 225 and 962 tokens/s. Those numbers match the rounded averages of the two release 4090.5 results in the 128K section. The [author's measurements](https://github.com/antoinewakim/Basalt-4090/blob/50a5f232a9fdfdd4e31e41c46045b65cc3fb27fe/docs/rtx-4090.md#measured) use separate conversation, structured and prose workloads. The separate [million-token experiment](https://github.com/antoinewakim/Basalt-4090/blob/50a5f232a9fdfdd4e31e41c46045b65cc3fb27fe/docs/rtx-4090.md#mistral-5-nanos-million-tokens) fills the context with a different prompt. On ERIS the three generation fixtures started with 39 tokens for conversation, 22 for prose and 97 for JSON. The 1M label describes capacity. In a separate retrieval experiment the author reported 25.8 seconds to first token and 231 tokens/s on one greedy answer with 253,797 input tokens.

On ERIS, each row below used one process and the median of three runs of the same seed-1 fixtures at 450 W. Placement was automatic. Use these as workload comparisons. They are separate from the matched A/B measurements above.

| Engine on ERIS | Capacity | Conversation tokens/s | Prose tokens/s | JSON tokens/s | Initial slots |
|---|---:|---:|---:|---:|---:|
| Combined | 128K | 157.6 | 176.3 | 811.0 | 4,756 |
| Basalt-4090 `50a5f232a` | 128K | 164.6 | 179.9 | 759.3 | 4,698 |
| Basalt-4090 `50a5f232a` | 1M | 159.5 | 184.4 | 732.7 | 5,133 |

```sh
basalt-bench --model Mistral-5-Nano-Preview-MXFP4.basalt -t conv,struct,prose -p 1024,4096,8192,16384,65536 -r 3 --seed 1 --gpu 0 -- --kv fp8 --max-context 131072
```

The 1M row changes the last argument to 1048576. At 128K, the full 4090 fork produced a median 14.63 tokens per verification window on JSON and 1.79 on conversation. Its draft acceptance was 97.69% and 55.40% respectively. Its 64K benchmark request actually read 59,331 tokens. Through the first token, the 128K runs reached 10,447 tokens/s on ERIS combined and 10,885 tokens/s on the 4090 fork, against the chart's 10,613. At 1M capacity the full fork reached 8,760 on that fixture. Engine-only prefill excludes some of the time to the first token.

The original launcher was also run with this command at 128K. It started with 5,220 slots and 542 MiB free and lost throughput on the second and third repetitions. Its JSON rate fell from 786 to 222 and 224 tokens/s. It repeatedly failed to reclaim the full expert loan. This is consistent with memory pressure, but the measurements cannot establish the cause. Those runs do not provide a stable speed baseline.

The 128K fork run averaged 50.8 GB/s during CPU expert batches. The full 46.31 GiB RAM expert pool was already CUDA-pinned. The author's relay for systems where some layers cannot be pinned has little to do in that case. Conversation took a median 10.69 ms per window, with 83.34% of expert lookups hitting VRAM. The author reports 7.94 ms for two- to four-row windows. The [timing breakdown](eris-mistral5-256k.md#where-the-time-goes) separates full steps from time inside the verifier.

The full fork alone did not reproduce the published decode rates on ERIS. The other system used a Ryzen 9 7950X, 64 GB and CUDA 13.5. Available VRAM, expert placement, memory bandwidth, compiler and background load were not matched across the two machines. No single hardware cause was isolated.

### 3D V-Cache and expert traffic on short prompts

The 9950X3D on ERIS has two eight-core chiplets. Windows groups logical CPUs 0–15 with 96 MiB of L3 and CPUs 16–31 with 32 MiB. [AMD places the extra cache below the cores](https://www.amd.com/en/products/processors/technologies/3d-v-cache.html). With eight cores active in both tests, placing them together on the larger cache helped. Reducing the pool to eight cores also gives up parallelism, so the comparison with the full pool matters more for daily use.

These are exploratory results from instrumented builds of [the ERIS engine](https://github.com/Fenix-Okami/Basalt-ERIS/commit/bb481379a8ac46f3d7bad40a12efc2f049489c0b). They did not change the defaults. Each row changes one setting. Rates are output tokens divided by total decode seconds for the indicated prompts. The last column counts the expert weights selected for transfer into VRAM per output token. It excludes other traffic and cannot measure physical DDR reads.

| Runs | Control → test | Conversation, tok/s | Prose, tok/s | Combined, tok/s | Promotion MiB/token |
|---|---|---:|---:|---:|---:|
| 03 | Eight cores split → eight on 96 MiB | 95.5 → 104.2 | 123.4 → 132.1 | 107.7 → 116.5 | Frozen |
| 05 | Default → align CPU work to eight rows | 95.8 → 93.5 | 124.2 → 120.4 | 108.2 → 105.3 | Frozen |
| 07 | Admission margin 2 → 3 | 143.7 → 139.7 | 157.9 → 154.3 | 150.5 → 146.6 | 14.33 → 10.68 |
| 08+15 | Default → promote only retained rows | 148.5 → 148.9 | 170.5 → 167.9 | 158.5 → 157.8 | 14.63 → 13.72 |
| 09+16 | Automatic → eight cores on 96 MiB | 155.9 → 152.3 | 173.7 → 172.9 | 164.2 → 162.0 | 14.35 → 13.64 |
| 10 | Automatic → pin all physical cores | 145.6 → 147.9 | 164.3 → 161.1 | 154.4 → 154.2 | 14.51 → 13.44 |
| 11 | One queue → a queue per chiplet | 137.1 → 133.9 | 151.4 → 160.2 | 143.8 → 145.9 | 15.29 → 13.55 |
| 12 | Pinned physical cores → SMT on 96 MiB | 139.2 → 138.1 | 162.8 → 162.3 | 149.6 → 149.2 | 14.94 → 14.25 |
| 13 | Admission margin 2 → 1 | 155.3 → 154.9 | 172.2 → 168.3 | 163.3 → 161.4 | 15.52 → 18.93 |
| 14+17 | Automatic → SMT on 96 MiB | 151.3 → 159.0 | 172.7 → 175.7 | 161.3 → 166.9 | 14.59 → 14.15 |

Placing 15 workers and their coordinator on the 16 logical CPUs of the V-Cache chiplet changed throughput by +5.3% in run 14 and +1.8% with the order reversed. The combined difference was +3.5%. CPU time per expert job fell from 60.7 to 55.6 µs. The transfer savings reversed sign between runs, so they do not explain the result on their own.

The admission margin is how many more lookups an expert needs than the one it would replace in VRAM. Raising that margin from two to three meant copying 25.4% less expert data into VRAM, but CPU jobs per token rose by 12.0%.

The [per-request measurements](eris-mistral5-short.tsv) used Mistral 5 Nano Preview MXFP4 on one RTX 4090 at 450 W. Each load ran conversation (39 tokens) then prose (22 tokens) four times, with a 1,200-token output cap per request. The 128K setting was capacity.

The outer two repetitions used the control and the middle two used the test, with the assignments reversed on runs 15–17. Runs 03 and 05 held expert placement fixed to expose CPU work. All other listed runs allowed promotions. In run 11 both sides used the same worker groups. Run 04 overlapped a compiler job and was excluded. Run 10 repeated the pinning comparison with adaptive placement. The automatic pool used 15 workers plus the coordinator. Each promotion counter spans one decode start to the next or shutdown. This can include the following short prefill.

```text
basalt-bench --model Mistral-5-Nano-Preview-MXFP4.basalt -t conv,prose -r 4 --seed 1 --gpu 0 -- --kv fp8 --max-context 131072 --spec 4 --expert-cache 4785
```

This command selects the workload. The experimental switches existed only in the diagnostic builds. The recorded mode numbers identify those tests. Cache state carries over between requests, and sampled outputs vary even with the same seed. Small differences require further replication.

- vc02 diagnostic build SHA-256 `d9fd5b945a8dc69e43bf601d52fdcba7cebd405d149f35dbfdc93e32c9f7b00f`
- vc03 diagnostic build SHA-256 `7c5d839130809f0124e4811d4adc05655be78634f8cf5c09773cbf5d1ec44e83`

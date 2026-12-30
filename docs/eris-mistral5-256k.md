# Mistral 5 Nano at 256K on ERIS

**Use [the ERIS profile](configuration/eris-mistral5.json)** with Mistral 5 Nano Preview MXFP4. It runs one request on GPU 0 with FP8 KV, dynamic vision and `spec: 4`. The engine can propose up to three tokens after the anchor. Leave the worker count, affinity, expert placement and VRAM reserve automatic. Single-card pinned-RAM runs now adapt the MTP draft layer's VRAM slots via [adaptive layer-28 LRU](eris-mtp.md) without changing target layers `0..27`. ERIS selected 15 CPU workers plus the coordinator and a 512 MiB reserve. All routed experts remain enabled.

For a new installation, place the example beside the pack or update its model path. Paths resolve relative to the configuration file. For an existing installation, copy just the model entry and keep the server settings.

The choice covers interactive text, structured output and edits to long conversations. It retains the [validated INT8 prompt operations](precision/mistral5.md#int8-prompt-products-on-ada) and [131,072-token checkpoint](eris.md#live-server-results). INT8 prompt arithmetic and the FP8 attention cache are independent. The two INT8 **KV** trials used different builds and lacked a paired quality check.

## Built-in benchmark

These measurements predate [adaptive layer-28 draft LRU](eris-mtp.md). See the [paired S-A-A-S and tight-VRAM tests](eris-mtp.md#standard-256k-s-a-a-s) for direct comparisons on the current engine.

All local figures here used [ERIS](eris.md#test-machine) with one RTX 4090 at **450 W**. The 262,144-token limit is capacity. Conversation, JSON and prose started with 39, 97 and 22 tokens respectively. Their columns show generated tokens/s. Prefill counts fresh input tokens/s.

| Method | Runs | Conversation | JSON | Prose | Prefill |
|---|---:|---:|---:|---:|---:|
| Dashboard, selected profile | 4 | 163.3 | 787.1 | 159.8 | 6,170 |
| CLI, ERIS | 4 | 165.3 | 847.2 | 171.2 | 8,252 |
| CLI, Basalt-4090 4090.5 on ERIS | 2 | 169.2 | 768.9 | 187.0 | 8,160 |

**Dashboard.** Open Share → Benchmark on an idle server. The table gives per-fixture medians for `live-s4`, `base4`, `bench4a` and `final4`. The app leaves the seed unset and times a 14,030-token prefill through the server. [Fixture order](console.md#benchmark) matters because the drafter learns across requests.

**CLI.** Run this command once per fresh start, with the pack path adjusted as needed. The table pools tokens divided by elapsed seconds across E1–E4 and F1–F2. The CLI fixes seed 1, uses its own sampling settings and reports engine prefill for 14,856 actual tokens. Its prefill and the dashboard rate cover different work.

```powershell
.\bin\basalt-bench.exe --model Mistral-5-Nano-Preview-MXFP4.basalt -t conv,struct,prose -p 16384 -r 1 --seed 1 --gpu 0 -o json -- --kv fp8 --max-context 262144 --spec 4
```

The [4090.5 results](https://github.com/antoinewakim/Basalt-4090/blob/50a5f232a9fdfdd4e31e41c46045b65cc3fb27fe/docs/rtx-4090.md#L157-L178) behind the 225 tokens/s chart used 128K capacity. [Running that build at 128K on ERIS](eris.md#interpreting-the-basalt-4090-chart) also fell short. At 256K the other build gained on prose mainly by emitting more tokens per step (1.74 vs 1.59). Its steps took 9.32 ms vs 9.31 ms. JSON slowed down.

## Why keep three drafts?

Reducing the installed engine’s `--spec` from 4 to 3 also shortens prompt lookup. Median dashboard JSON fell from 787 to 301 tokens/s. The [upstream lookup change](https://github.com/jesdga95/basalt/commit/2e6ae383c6d6126a5fb9d533296938cd14afce96) raised width 3 to 651 tokens/s in two trials. Width 4 already allows a 32-row lookup window on this single-slot setup.

A separate diagnostic build kept the full drafter resident. In the depth test it changed only the maximum number of neural proposals between requests. JSON still reached 32-row lookup windows even with neural proposals disabled. The same process ran all 11 four-part suites, including two kernel experiments, after one 25-second startup. The table uses conversation and prose together.

| Run | Neural cap | Tokens/step | ms/step | Steps/s | Tokens/s |
|---|---:|---:|---:|---:|---:|
| L7 | 3 | 1.69 | 11.20 | 89.3 | 150.9 |
| L8 | 2 | 1.60 | 10.08 | 99.2 | 158.9 |
| L9 | 1 | 1.55 | 9.37 | 106.8 | 165.1 |
| L10 | 0 | 1.04 | 7.89 | 126.8 | 131.5 |
| L11 | 3 | 1.68 | 10.16 | 98.4 | 165.2 |

One draft cut step time but emitted fewer tokens per step. Its single pass finished within 0.2 tokens/s of the final three-draft pass. The two three-draft controls differed by over 14 tokens/s. That spread makes a change to the default hard to justify.

Both kernel trials kept the three-draft cap. The [sparse dense-layer projection](https://github.com/antoinewakim/Basalt-4090/commit/201a74ad9d4b7e28e6604edf760729ea57d7313b) moved pooled text throughput from 160.3 to 159.4 tokens/s (controls L1 and L4, tests L2 and L3). The [split residual kernel](https://github.com/antoinewakim/Basalt-4090/commit/c092fbbe4d21f8c1b0e69fc6e651d7029064f904) moved it from 156.8 to 165.6 (controls L4 and L7, tests L5 and L6). Separate fresh starts R1 and R2 averaged 163.3 against 168.1 for ERIS. Expert placement and system load varied. Neither experiment established a repeatable gain and matching quality. The live switches and alternate kernels remain outside the release.

## Where the time goes

The dashboard’s final conversation took 7,133.2 ms for 636 complete decode steps, or **11.22 ms/step**. That includes drafting, verification and sampling. The 4090.5 author reports 7.94 ms for windows of two through four rows without specifying the exact timing boundaries. In the four ERIS CLI starts, the median [verification interval](../src/program/bench_sessions.cpp#L37) across conversation and prose windows of those widths was **8.44 ms**. Including the logged work before and after verification brought the median to **9.27 ms**. Both medians exclude prompt lookup. Subtracting 7.94 from 11.22 would mix different measurements.

A paced reader alternated between a 256 KiB region that fits in cache and a 512 MiB region that streams from RAM. Each run used the same single reader thread and a fresh instrumented engine. Order was K1, M1, M2, K2. These are mean times over two- to four-row conversation and prose windows excluding lookup.

| Reader | Windows | CPU expert jobs/window | GPU wait, ms | Other verification, ms | Verification, ms |
|---|---:|---:|---:|---:|---:|
| Cached | 2,391 | 75.20 | 3.94 | 6.64 | 10.57 |
| Streaming | 2,754 | 75.28 | 4.93 | 6.70 | 11.63 |

Extra memory traffic added about 1.05 ms to verification, including 0.99 ms more GPU wait, using the unrounded measurements. The wait includes synchronization with the CPU expert pool. The experiment shows sensitivity to competing reads. It cannot isolate DIMM frequency or predict an upgrade. In the [CPU placement tests](eris.md#3d-v-cache-and-expert-traffic-on-short-prompts) at 128K, using both threads on each V-Cache core gained 5.3% in one run and 1.8% with the order reversed. The tests changed thread placement and core sharing together. We kept automatic placement because the gain has yet to be confirmed at 256K.

In a separate 128K test, reducing the VRAM reserve from 512 to 256 MiB lifted pooled conversation and prose throughput from 162.3 to 163.2 tokens/s. Prose alone fell from 170.0 to 167.2. We kept the extra headroom.

## Measurement record

[Per-request measurements](eris-mistral5-256k.tsv) cover 13 complete dashboard suites, 19 fresh CLI starts and 11 suites on one diagnostic load. Each group of four rows follows the built-in fixture order. For prefill, `tokens` and `ms` describe the input. For generation they describe the output. Divide total output tokens by total decode seconds for pooled throughput, or by total windows for tokens per step. Slot counts are initial allocations. The engine may lend slots to the prompt and reclaim them later. `NA` marks an unavailable or inapplicable metric.

The reference CLI builds were ERIS with the [Mistral changes](https://github.com/Fenix-Okami/Basalt-ERIS/commit/bb481379a8ac46f3d7bad40a12efc2f049489c0b) and CUDA 13.0, or the linked 4090.5 source and CUDA 13.5. The live diagnostic build retained both weight layouts. All 44 diagnostic requests read fresh prompts, but expert placement and drafting history carried over. These warm runs test switching behavior. They do not replace cold-start or paired quality checks.

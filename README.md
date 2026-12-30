<img src="serve/web/mark.svg" width="68" alt="" align="right">

# Basalt-ERIS

**Local inference on one RTX 4090.** This experimental fork of [Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) runs MoE models whose experts span GPU and system memory on a shared Windows desktop, alongside an opt-in [Drama 3 speech backbone](docs/model-file/drama3.md). The main LLM benchmark target is Mistral 5 Nano Preview MXFP4 on a Ryzen 9 9950X3D.

![ERIS desktop with an RTX 4090, a Ryzen 9 9950X3D, four DDR5 modules and an NVMe SSD](docs/assets/eris-hardware.png)

**ERIS** · RTX 4090 24 GB at 450 W · Ryzen 9 9950X3D · 192 GiB DDR5 (4 × 48 GiB at 4,200 MT/s) · Samsung 990 PRO 4 TB

[Run on Windows](#run-on-windows) · [Adaptive MTP study](docs/eris-mtp.md) · [Long-context & 256K tests](docs/eris.md#live-server-results) · [Quality](docs/precision/mistral5.md#int8-prompt-products-on-ada) · [Upstream guide](docs/basalt-ada.md)

## What changed

### Adaptive MTP draft experts (Mistral 5)

Mistral 5's MTP draft block (layer 28, `512` experts, `top_k = 10`) skips CPU fallback on an RTX 4090, so any selected draft expert outside VRAM contributes zero. Previously, layer 28 never logged its router picks or promoted experts—and [mistral5-72x512.prof](data/profiles/mistral5-72x512.prof) stores identity order `0..511` on layer 28—leaving the drafter frozen on raw file-order experts `0..N-1`.

ERIS now runs **adaptive runtime LRU promotion on layer 28** automatically on single-card pinned-RAM runs, overlapping draft DMA behind the 72-layer verification pass and refreshing only layer 28's `4 KiB` device table slice on the next draft round. Target layers `0..27` keep their exact weighted slot budget, startup placement, and rounding.

| Test (RTX 4090 450 W, 256K FP8 KV, `--spec 4`) | Previous ERIS (static draft) | Adaptive layer-28 | Change |
|---|---:|---:|---:|
| **Standard auto (`4,930` / `313` draft slots, 4-run S-A-A-S pooled)** | **158.0 tok/s** (`1.771` t/w) | **167.5 tok/s** (`1.810` t/w) | **+6.0%** (`+2.2%` t/w) |
| Standard auto — matched ~50 GB/s CPU RAM (`S1` vs `A2`) | 163.4 tok/s (`1.782` t/w) | **172.0 tok/s** (`1.826` t/w) | **+5.3%** (`+2.5%` t/w) |
| Standard auto — neural 1st-match rate (warm `>100w`) | 56.1% (`56.1%`) | **59.7%** (`59.4%`) | **+3.6 pp** (`+3.3 pp`) |
| **Tight VRAM (`--vram-reserve-mib 6144`, `~201` draft slots)** | **103.3 tok/s** (`1.568` t/w) | **109.5 tok/s** (`1.713` t/w) | **+6.0%** (`+9.2%` t/w) |
| Tight VRAM — conversation alone (`conv`) | 78.8 tok/s (`1.567` t/w) | **88.2 tok/s** (`1.783` t/w) | **+11.9%** (`+13.8%` t/w) |

The baseline (`Previous ERIS`, commit `1ce3b0d2`) is Basalt-ERIS immediately before this change—same INT8 prompts, 131K checkpoints, and weighted slot counts, but with static file-order draft experts (`0..N-1`). On the standard 4-run test, the second baseline pass (`S2`) hit a lower background DDR5 rate (`37.6 GB/s`), so the matched ~50 GB/s pair (`S1` vs `A2`) and hardware-independent `tok/window` / first-match metrics give the cleanest view. Under tight VRAM (simulating 256K KV slot pressure), adaptive layer-28 gained **+9.2% tokens/window** even with 29 fewer slots and 5.4% slower CPU RAM. [Full method, notes and raw TSV](docs/eris-mtp.md)

### Long-context prompts & checkpoints

- **INT8 prompt products** on Ada tensor cores (scoped to Mistral 5; expert weights stay native MXFP4) cut 260K prompt reads by **8.7–9.8%** (`29.79 → 27.19 s`, `30.59 → 27.59 s`) with paired KLD improvement (`−0.000106 ± 0.000036` across 417 conversations). [Precision details](docs/precision/mistral5.md#int8-prompt-products-on-ada)
- **131,072-token checkpoints** cut prompt processing after a late edit at 260K from **30.25 s to 14.68 s (−51.5%)**. [Live server results](docs/eris.md#live-server-results)
- **Windows desktop VRAM accounting** & bounded dynamic vision retries keep the 512 MiB reserve intact on a shared desktop.
- **Drama 3 speech backbone** (`-DBASALT_BUILD_DRAMA3=ON`, opt-in shared library) reuses the `qwen35` converter and one-row NVFP4 decoder for Fish Omni checkpoints. [Drama 3 format & API](docs/model-file/drama3.md)

## What still limits decode speed

- **System RAM bandwidth.** Four 48 GiB DDR5 DIMMs at 4,200 MT/s sustain roughly **46–55 GB/s** on CPU expert batches and are sensitive to competing memory traffic ([timed breakdown](docs/eris-mistral5-256k.md#where-the-time-goes)).
- **CPU wait during verification.** Even with improved draft acceptance, decode remains bounded by verification windows waiting on off-card MXFP4 experts streamed from DDR5.

## Run on Windows

1. [Build for Ada](docs/windows-build.md) with CUDA architecture 89 (or `cmake --workflow --preset eris`).
2. Copy the [ERIS Mistral 5 profile](docs/configuration/eris-mistral5.json) (or merge its model entry into your `basalt_config.json`) and point `model` to your local `.basalt` pack.
3. From the repository root, check the installation and start the server:

```powershell
.\bin\basalt.exe doctor --config basalt_config.json
.\bin\basalt.exe serve --config basalt_config.json
```

Open the [local console](http://127.0.0.1:8080/). Adaptive layer-28 draft LRU activates automatically on single-card pinned-RAM runs with `spec: 4` (check the startup log for `draft experts: adaptive LRU active on layer 28`).

## Does 3D V-Cache help?

<details>
<summary>Ryzen 9 9950X3D L3 layout and 128K affinity tests</summary>

The two chiplets have 96 MiB and 32 MiB of L3. In the [128K affinity tests](docs/eris.md#3d-v-cache-and-expert-traffic-on-short-prompts), pinning workers to the larger cache gained 3.5% with two threads per core and lost 1.4% with one. Scheduling changed alongside cache access, so CPU affinity stays automatic.

[![Ryzen 9 9950X3D cache layout and connections to the I/O die](docs/assets/eris-vcache.svg)](docs/assets/eris-vcache.svg)

</details>

[Mistral 5 Nano](docs/models/mistral5.md) · [Muse Glimmer 1.5](docs/models/museglimmer.md) · [Drama 3](docs/model-file/drama3.md) · [Earlier 256K tests](docs/eris-mistral5-256k.md) · [Credits](docs/basalt-ada.md#credits) · [MIT license](LICENSE)

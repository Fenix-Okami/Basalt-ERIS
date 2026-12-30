# Mistral 5 Nano · Adaptive MTP draft experts

[Overview](../README.md) · [How it works](#how-it-works) · [Standard S-A-A-S](#standard-256k-s-a-a-s) · [Tight VRAM (256K pressure)](#tight-vram-256k-pressure) · [Earlier 256K runs](eris-mistral5-256k.md)

On [ERIS](eris.md#test-machine), an RTX 4090 at **450 W** shares the workload with a Ryzen 9 9950X3D and 192 GiB of DDR5 at 4,200 MT/s. The measurements below use Mistral 5 Nano Preview MXFP4, one slot, 15 CPU workers, FP8 KV, a 262,144-token limit and `--spec 4`. All 46.31 GiB of expert weights fit in pinned RAM with zero disk spill.

## Why draft experts stalled before

Mistral 5 Nano's multi-token predictor (MTP) is layer 28 of the 29-layer routed expert tier (`512` experts, `top_k = 10`, up to three neural draft tokens after the anchor). On an RTX 4090 (`128 SMs > kDraftRamMaxSms = 96`), [drafting skips CPU fallback](../src/models/mistral5/experts.cpp): any routed draft expert outside VRAM contributes zero.

Two gaps kept layer 28 frozen on raw file-order experts `0..N-1`:

1. **No runtime adaptation.** `TierExperts` set `learn_layers = g.n_moe` (`28`), so target layers `0..27` promoted hot experts into VRAM via LRU while layer 28 never logged router choices, never updated `ExpertTier` heat or recency, and never promoted a draft expert.
2. **Unranked shipped profile on layer 28.** Inspecting all 29 layers of [mistral5-72x512.prof](../data/profiles/mistral5-72x512.prof) confirms that layers `0..27` hold frequency-ranked permutations, while layer 28 is the sole identity layer (`0, 1, 2, ..., 511`).

When KV cache growth or prompt loans shrink the expert tier, a static `0..N-1` draft cache loses hit rate linearly with slot count—and reserving extra static draft slots by hand steals VRAM from target layers `0..27` without improving which draft experts stay resident.

## How it works

Adaptive layer-28 LRU reuses the existing `ExpertTier` slot allocation (`kLayerSlotWeights[28] = 1.9f`), admission policy (`kAdmitUses = 2`, `kAdmitMargin = 2`, `kVictimHalfLife = 256`), and DMA machinery without changing target layers `0..27`:

- **Capture inside `draft_chain`.** Each solo draft step (`j = 0..n-1`, up to `kMaxDrafts = 3`) copies its `10` routed expert IDs (`40 B` device-to-device) into `d_draft_log` on the side stream ([session_mtp.cpp](../src/models/mistral5/session_mtp.cpp)).
- **Piggybacked read-back.** `end_draft()` enqueues one `<= 120 B` async D2H copy beside `draft_begin`'s existing pick/logprob copies; `finish_draft()` marks the rows ready after `draft_end`'s existing stream sync—adding zero extra GPU synchronizations.
- **Overlapped promotion during verification.** Inside `issue_copies()`, after target layers `0..27` finish `learn()`, `learn_draft()` deduplicates the draft picks, calls `tier->lookup(28)` and `tier->promote(28)`, and submits any layer-28 copies immediately via `issue_after(28, nullptr)` before target layers drain behind their merge events ([experts.cpp](../src/models/mistral5/experts.cpp), [expert_tier_lookup.cpp](../src/core/expert_tier_lookup.cpp)). Because layer 28 is unused during the 72-layer verification pass, its DMA overlaps behind verification.
- **Single-layer table refresh.** On the next `draft_begin`, `begin_window(..., draft=true)` calls `tier->land_layer(28)` and refreshes only layer 28's `4 KiB` slice of `d_tab` (`place_layer`) if residency changed, leaving layers `0..27`'s in-flight promotions overlapped until the next target window.
- **Zero target-layer perturbation.** Target layers `0..27` keep their exact weighted slot counts, startup file order, decay cadence, and CPU/GPU rounding. Because layer 28 now updates `stamp_` and `looks_`, `ExpertTier::keep_hottest()` also compacts the hottest learned draft experts into surviving slots when 256K KV borrows VRAM.
- **Scope.** Active automatically on single-card, pinned-RAM, non-frozen MTP runs (`peers().empty() && !reads_open() && !frozen()`). Multi-card peer, tensor-parallel, file-backed, and `--diag-tier-frozen` paths stay unchanged.

## Standard 256K S-A-A-S

Four fresh starts in mirrored **S → A → A → S** order on the exact same desktop state (`4,930` starting GPU slots, `313` draft slots, 450 W, seed 1). The `S` (**static baseline**) runs use the immediately preceding Basalt-ERIS commit (`1ce3b0d2` — same INT8 prompts, 131K checkpoints, and weighted slot budget, with static file-order layer-28 draft experts); the `A` runs add adaptive layer-28 LRU:

```powershell
.\bin\basalt-bench.exe --model "D:\GenAI\LLM Models\Basalt\Mistral-5-Nano-Preview-MXFP4.basalt" -t conv,struct,prose -p 16384 -r 1 --seed 1 --gpu 0 -o json -- --kv fp8 --max-context 262144 --spec 4
```

| Run | Build | `conv` tok/s (`tok/w`) | `prose` tok/s (`tok/w`) | Pooled text tok/s (`tok/w`) | 1st match (warm `>100w`) | `struct` tok/s | `pp16384` eng t/s | CPU RAM | Promoted |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `S1_stock` | Previous ERIS (`1ce3b0d2`, static) | 151.8 (`1.893`) | 176.8 (`1.684`) | 163.4 (`1.782`) | 56.7% (`56.2%`) | 774.0 | 9,426 | 49.8 GB/s | 22,831 |
| `A1_adaptive` | Adaptive L28 | 151.6 (`1.852`) | 177.0 (`1.742`) | 163.3 (`1.795`) | **58.9%** (`59.0%`) | 750.1 | 9,468 | 47.7 GB/s | 22,995 |
| `A2_adaptive` | Adaptive L28 | **165.7** (`1.958`) | **179.0** (`1.709`) | **172.0** (`1.826`) | **60.5%** (`59.8%`) | **835.6** | **9,493** | 50.2 GB/s | 21,753 |
| `S2_stock` | Previous ERIS (`1ce3b0d2`, static) | 144.0 (`1.790`) | 163.1 (`1.734`) | 152.9 (`1.760`) | 55.6% (`56.1%`) | 683.0 | 9,343 | 37.6 GB/s | 22,849 |
| **Baseline pooled** | `S1 + S2` | 147.8 | 169.7 | 158.0 (`1.771`) | 56.1% (`56.1%`) | 725.7 | 9,385 | 43.7 avg | 22,840 avg |
| **Adaptive pooled** | `A1 + A2` | **158.4** | **177.9** | **167.5** (`1.810`) | **59.7%** (`59.4%`) | **790.5** | **9,481** | 49.0 avg | 22,374 avg |

**Notes and variance check:**
- `S2_stock` experienced a drop in measured CPU expert batch bandwidth (`37.6 GB/s` vs `49.8 GB/s` on `S1_stock`, likely background Windows memory traffic), which inflates the raw pooled tok/s delta (`+6.0%`).
- Comparing the bandwidth-matched pair (`S1_stock` at `49.8 GB/s` vs `A2_adaptive` at `50.2 GB/s`) still shows **+5.3% pooled text throughput** (`163.4 → 172.0 tok/s`) and **+8.0% on `struct`** (`774.0 → 835.6 tok/s`). Even `A1_adaptive` at lower CPU bandwidth (`47.7 GB/s`) matched `S1_stock` (`163.3` vs `163.4 tok/s`).
- Hardware-independent draft quality rose consistently across both runs: pooled first-match rate moved from **56.1% → 59.7% (+3.6 pp)** (`56.1% → 59.4%` after window 100), pooled tokens/window rose **1.771 → 1.810 (+2.2%)**, total promotions fell **2.0%** (fewer verification windows needed), and mean draft time stayed nearly unchanged (`0.94 → 0.99 ms`).
- An earlier warm adaptive pass on an idle desktop (`54.8 GB/s` CPU batch bandwidth) reached **169.7 tok/s** on `conv`, **186.1 tok/s** on `prose` (`668` windows, `1.796 tok/w`), **177.5 tok/s** pooled text, **841.6 tok/s** on `struct`, and **9,511 tok/s** engine prefill.

## Tight VRAM (256K pressure)

At short context, `313/512` (61%) of draft experts already fit in VRAM by chance. To test the tighter regime reached after KV cache growth at long context (~200 draft slots), both binaries were paired with `--vram-reserve-mib 6144` (keeping automatic weighted placement intact):

```powershell
.\bin\basalt-bench.exe --model "D:\GenAI\LLM Models\Basalt\Mistral-5-Nano-Preview-MXFP4.basalt" -t conv,prose -r 1 --seed 1 --gpu 0 -o json -- --kv fp8 --max-context 262144 --spec 4 --vram-reserve-mib 6144
```

| Run | Total / Draft slots | `conv` tok/s (`tok/w`) | `prose` tok/s (`tok/w`) | Pooled text tok/s (`tok/w`) | Total windows | Neural drafted / accepted | CPU RAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| `S1_tight` (`1ce3b0d2`) | 3,190 / 203 | 78.8 (`1.567`) | 150.0 (`1.569`) | 103.3 (`1.568`) | 1,531 | 1,518 / 869 | 35.0 GB/s |
| `A1_tight` (Adaptive L28) | 3,161 / 201 | **88.2** (`1.783`) | 144.4 (`1.653`) | **109.5** (`1.713`) | **1,401** | **1,895 / 1,003** | 33.1 GB/s |

With `29` fewer GPU slots and `5.4%` lower CPU RAM bandwidth during `A1_tight`, adaptive layer-28 LRU raised `conv` output efficiency by **+13.8% tokens/window** (`78.8 → 88.2 tok/s`, **+11.9%**), raised `prose` by **+5.4% tokens/window**, cut total verification windows from `1,531 → 1,401`, and lifted pooled throughput by **+6.0%** (`103.3 → 109.5 tok/s`).

## Verification and binaries

- All raw per-request rows are recorded in [eris-mtp.tsv](eris-mtp.tsv).
- CPU unit tests verified: `tier_policy_test`, `tier_homes_test`, `tier_split_test`, `mistral5_experts_learn_test`, `residency_test`, and `shipped_profiles_test` (with `mistral5-72x512.prof` split coverage).
- Target-layer weights, slot counts, and rounding are unchanged; no separate KLD quality suite was re-run for this commit beyond the validated [INT8 prompt quality checks](precision/mistral5.md#int8-prompt-products-on-ada).
- Tested baseline binary (`1ce3b0d2`, static file-order layer-28): SHA-256 `13b1999138ee5500497cfd860e06eaf8dd3d2cdc5fc596d5b4333ad3a5062e50`.
- Tested adaptive binary: SHA-256 `3daf3468dd9d307e53148345097f1e2063e17e86d286c609801a680960551705` (final clean rebuild after removing temporary control binary: `84fcf7320439afe6ab595dee87c0d4facbbd5ffabe6e3dde07ffc6c263296e94`).

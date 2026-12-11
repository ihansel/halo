# Submission — `opt-inkling`

## Track

- Track: `opt-inkling`
- Model: `thinkingmachines/Inkling-2-Mini`
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `inkling2-mini-sft-lora-1gpu`
- Additional modularity rows verified: `inkling2-small-sft-lora-ep4` (`thinkingmachines/Inkling-2-Small`, 4× B300) and `inkling2-small-tokenization-cpu16` (16× CPU, shared Inkling-2 tokenizer)
- Best-use tracks: `modal`
- Team lead: `@ihansel`
- Public writeup (no sign-in): https://huggingface.co/spaces/ihansel/halo-opt-inkling
- Redacted agent trajectories: https://huggingface.co/datasets/ihansel/halo-opt-inkling-trajectories
- Branch of the public fork that holds the final code: `opt-inkling`

## What changed and why

Profiling baseline `inkling2-mini-sft-lora-1gpu` on 1× NVIDIA B300 (`d18283633f24`, `3,200.3 tok/s/GPU` geometric mean) revealed five dominant bottlenecks: (1) compiled FlexAttention materializing relative-bias/score overhead across 48 looped layers, (2) 399 FP32 `BlockAttentionResidual` / `MessageAttentionResidual` / `MessageGate` SGEMM and copy ops per step, (3) eager FP32 `SoftcappedSwiGLU`, `ShortConvolution`, `DynamicShortConvolution`, and un-striped `201,024`-vocab softcapped cross-entropy causing 189–259 GiB VRAM peaks, (4) 240+ FP32 SIMT SGEMMs from PEFT LoRA adapters plus Python/CUDA launch overhead at short contexts, and (5) BF16 frozen MoE weight bandwidth and host-syncing routing offsets. Across 9 files (`271.1 KiB` total, zero edits to `scripts/benchmarks/reference/`), we implemented:

- **Blackwell SM100 CuTe-DSL Relative-Bias Attention + FA4 Far Split** ([`halo/kernels/inkling2_flash_rel_attn.py`](../halo/kernels/inkling2_flash_rel_attn.py), [`halo/models/attention/inkling2_relative_flex.py`](../halo/models/attention/inkling2_relative_flex.py)): Branchless `[B, H, Q, 1024]` `score_mod`, zero-atomic `score_mod_bwd`, single-pass Triton sink epilogue, exact `logsumexp` FA4 far-triangle split for `Q >= 2048` full attention, native `[B, Q, H, D]` strides, per-checkpoint attention replay, and a verified `T * B >= 2048` shape gate (`1024x1` falls back to our portable two-phase Triton FlashAttention; `2048x1` is `2.07×` sliding / `1.44×` full faster on SM100).
- **Zero-Sync DeepGEMM FP8 Frozen MoE + `-22.8 GiB` In-Place Weight Replacement** ([`halo/kernels/inkling2_deepgemm_moe.py`](../halo/kernels/inkling2_deepgemm_moe.py), [`halo/distributed/expert_parallel/families/inkling2.py`](../halo/distributed/expert_parallel/families/inkling2.py)): 128-aligned fixed-capacity routing scatter with zero host syncs, fused permute / SwiGLU / coalesced-2D combine-bwd `1×128` FP8 Triton kernels, `deep_gemm` grouped FP8 GEMMs (`1×128` activation × `128×128` weight, FP32 accumulation), in-place release of `45.6 GiB` frozen BF16 expert weights (`-22.8 GiB` net VRAM), and MoE-only self-checkpointing on `EPInkling2MoELayer` (`EP=1`).
- **Fused Inkling-2 Triton Kernels, BF16 PEFT LoRA, Selective GC & CUDA Graphs** ([`halo/kernels/inkling2_kernels.py`](../halo/kernels/inkling2_kernels.py), [`halo/models/families/inkling2.py`](../halo/models/families/inkling2.py)): Fused Triton kernels for Block/Message Attention Residual, SoftcappedSwiGLU, Striped BF16 Softcap Vocab-Cut FLCE, static & dynamic ShortConvolution, MessageGate blend, sigmoid output gate, and L2Clip; BF16-cast PEFT LoRA (`addmm_`), calibrated selective GC (`>36k` token headroom keeping 49k-token batches `40 GiB` below baseline), and graphed 48-layer text decoder (`make_graphed_callables` for `B*S <= 8192`).
- **Batched Rust CPU16 Raw-Text Tokenization** ([`halo/data/pipeline/text_rows.py`](../halo/data/pipeline/text_rows.py), [`halo/data/preprocessed/tokenization.py`](../halo/data/preprocessed/tokenization.py)): `encode_batch_fast` with fused rejection yielding bit-exact SHA-256 token IDs.

## Result

**Headline (`inkling2-mini-sft-lora-1gpu`, 1× NVIDIA B300, 3 interleaved repeats per side, 25 steps, seed 42, base `d18283633f24`, head `ab14e1be9e59`):**
- **Geometric mean throughput:** **`3,200.3 → 13,501.3 tokens/s/GPU` = `4.2187× (+321.87%)`** across all 11 unique sweep points (12 row points; `32k batch max = 1`).
- **Correctness:** **100% PASS** (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean` passed on every repeat; `240/240` stepped parameters matched base; **0 OOMs**, **0 regressions**, **0 noise-margin points**). Startup (`time_to_window`) also improved on all 12 points (e.g. `121.1s → 65.6s` at `16k×3`).

| Point | Base (tok/s/GPU) | Head (tok/s/GPU) | Speedup | Base Peak GiB | Head Peak GiB | Checks (3 repeats) |
|---|---:|---:|---:|---:|---:|---|
| `seq 1k, batch 1` | `1,158.0` | **`6,781.0`** | **`5.856×`** | `53.6` | **`50.2`** (`-3.4`) | All 7 OK |
| `seq 1k, batch 32` (`max`) | `3,372.3` | **`16,545.6`** | **`4.906×`** | `189.0` | `230.7` | All 7 OK |
| `seq 2k, batch 1` | `2,396.0` | **`10,962.2`** | **`4.575×`** | `58.0` | `58.7` | All 7 OK |
| `seq 2k, batch 16` (`max`) | `3,822.8` | **`15,492.8`** | **`4.053×`** | `189.0` | `232.9` | All 7 OK |
| `seq 4k, batch 1` | `3,780.0` | **`13,769.8`** | **`3.643×`** | `66.7` | `78.6` | All 7 OK |
| `seq 4k, batch 12` (`max`) | `3,900.5` | **`14,574.7`** | **`3.737×`** | `258.9` | **`218.1`** (`-40.8`) | All 7 OK |
| `seq 8k, batch 1` | `3,923.9` | **`15,634.1`** | **`3.984×`** | `84.2` | `121.1` | All 7 OK |
| `seq 8k, batch 6` (`max`) | `3,925.8` | **`14,299.9`** | **`3.643×`** | `258.9` | **`218.6`** (`-40.3`) | All 7 OK |
| `seq 16k, batch 1` | `3,706.4` | **`16,231.0`** | **`4.379×`** | `119.1` | `208.5` | All 7 OK |
| `seq 16k, batch 3` (`max`) | `3,699.7` | **`14,000.5`** | **`3.784×`** | `258.9` | **`218.9`** (`-40.0`) | All 7 OK |
| `seq 32k, batch 1` (`max=1`) | `3,237.9` | **`13,986.2`** | **`4.320×`** | `189.0` | `232.9` | All 7 OK |

### Cumulative Ablation Progression (Pass 1 → Official Pass 8a)

| Pass | Commit | Key Additions | Geo-Mean vs Base | Peak tok/s/GPU |
|---|---|---|---:|---:|
| Baseline | `d1828363` | Stock Halo 1.3.0 (`inkling2_relative_flex` + eager modules) | `1.000×` | `3,926` |
| Pass 1 | `936e2821` | Fused Block/Message Residual + SoftcappedSwiGLU + Striped Softcap FLCE + RMSNorm/MessageGate | `1.460×` (3-pt) | `6,438` |
| Pass 2 | `704eb241` | Batched FlexAttn + Fused Static/Dynamic ShortConv + Selective GC | `2.031×` (6-pt) | `9,752` |
| Pass 3 | `39be7df6` | Fused MoE Permute/Combine + Cached Conv Weights + BF16 Frozen MessageGate | `2.057×` (6-pt) | `10,158` |
| Pass 4 | `b306d4dc` | Two-Phase Triton Flash Rel-Attn + FA4 Far Split (`Q>=8k`) + Native QKV Strides + GC Replay | `2.820×` (6-pt) | `12,294` |
| Pass 5 | `0fa90e63` / `5228fc5a` | Graphed Text Decoder (`B*S<=4k`) + `searchsorted` MoE + `OPT-09` Rust CPU16 (`2.093×`) | `3.009×` (6-pt) | `12,294` |
| Pass 6 | `c5d19213` | BF16 PEFT LoRA (`addmm_`) + Fused Sigmoid Gate & L2Clip + 8k CUDA Graphs + MoE Ckpt | `3.528×` (7-pt) | `13,252` |
| Pass 7 | `e4c4d3df` | Blackwell SM100 CuTe-DSL Near-Band Attention + `Q>=2k` FA4 Far Split (`OPT-29`) | `3.785×` (7-pt) | `15,164` |
| **Pass 8a (Official)** | **`ab14e1be`** | **Zero-Sync DeepGEMM FP8 Frozen MoE (`-22.8 GiB`) on `EPInkling2MoELayer` + `>36k` GC Headroom** | **`4.219×` (11-pt, 3-rep)** | **`16,546`** |

### Cross-Scale Modularity & Unit Tests (Exact Same Commit `ab14e1be`)
- **`inkling2-small-sft-lora-ep4` (4× B300, EP=4, frozen NVFP4/MXFP8 experts, Halo `recording.py` + `torchrun`):** `1024x1` `592.8 → 730.7 tok/s/GPU` (**`1.233×`**, `digests=True`, `s1 +0.615%`, `m25 -0.034%`); `4096x1` `1,343.8 → 2,176.5 tok/s/GPU` (**`1.620×`**, **`-2.81 GiB/GPU`** VRAM, `digests=True`, `s1 -0.030%`, `m25 +0.002%`).
- **`inkling2-small-tokenization-cpu16` (16× CPU, 20k FineWeb-Edu rows):** `1,381.1 → 2,890.6 rows/s` (**`2.093×`**, bit-exact SHA-256 `acd3e64c...`).
- **Halo Official Unit Tests:** `9/9` GPU tests (`test_inkling2_relative_flex.py`, `test_inkling2_block_residual.py`) and `159/159` CPU tests pass.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

Needs 1× NVIDIA B300 GPU (~2 minutes per launch inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`). To reproduce the full 3-repeat, 12-point comparison (~4h43m on 1× B300):

```bash
python scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu --base d18283633f241412d888c2d9a3c3858698be38bd --repeats 3 --points all
```

## Platforms used

- **Modal (`modal.com`):** Executed all remote 1× B300, 4× B300, and 16× CPU profiling, microbenchmarks, parity/unit test suites, iterative `compare.py` previews, the official 3-repeat 12-point sweep (`ap-D6AyQaPDMbJO01urauNMtL`, 4h43m on 1× B300), and the 4× B300 `inkling2-small-sft-lora-ep4` modularity run (`ap-ctNGRYZ0dAGeDDLzrKOXgs`, 15m37s), using persistent Modal Volumes (`halo-hf-cache`) for pinned HF model snapshots and canonical datasets (total Modal compute ~\$118.32).

## What it builds on

- White Circle Halo v1.3.0 (`d18283633f241412d888c2d9a3c3858698be38bd`), FlashAttention-4 / CuTe-DSL SM100 (`flash_attn.cute`), DeepGEMM 2.8.2 (`deep_gemm`), Hugging Face `tokenizers` (`encode_batch_fast`), and `transformers 5.24.1` Inkling-2 modeling.

## Limits

- **Numerical disclosure:** Frozen MoE expert GEMMs in EP=1 LoRA SFT use DeepGEMM FP8 (E4M3, `1×128` act × `128×128` weight, FP32 accumulation; toggleable via `HALO_INKLING2_DEEPGEMM_MOE=off`), while all trainable LoRA weights, router, residuals, norms, convolutions, attention, and CE loss remain BF16/FP32. All official loss parity gates pass across all 3 repeats of all 12 points.
- **Hardware & scope:** SM100 CuTe-DSL attention and DeepGEMM FP8 target Blackwell (SM100/SM103), with automatic portable Triton/BF16 fallbacks for Hopper/Ampere, `T*B <= 1024`, non-256 lengths, trainable experts, and `EP > 1`. Selective GC and CUDA Graphs (`B*S <= 8192`) apply on single-GPU runs only. Measured on B300 only; H100/H200/B200/RTX 6000 PRO were not tested.
- **CPU test warnings:** The 50 `os.fork()` `DeprecationWarning`s seen in Halo's upstream CPU data-prep tests originate in upstream Hugging Face `datasets` (`multiprocess/popen_fork.py:66`); our diff creates zero multiprocessing pools.

## Acknowledgment

- Rules read and accepted by: @ihansel, 2026-12-11

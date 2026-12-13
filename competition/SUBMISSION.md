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

Profiling baseline `inkling2-mini-sft-lora-1gpu` on 1× NVIDIA B300 (`d18283633f24`, `3,200.3 tok/s/GPU` geometric mean) revealed five dominant bottlenecks: (1) compiled FlexAttention materializing relative-bias/score overhead across 48 looped layers, (2) 399 FP32 `BlockAttentionResidual` / `MessageAttentionResidual` / `MessageGate` SGEMM and copy ops per step, (3) eager FP32 `SoftcappedSwiGLU`, `ShortConvolution`, `DynamicShortConvolution`, and un-striped `201,024`-vocab softcapped cross-entropy causing 189–259 GiB VRAM peaks, (4) 240+ FP32 SIMT SGEMMs from PEFT LoRA adapters plus Python/CUDA launch overhead at short contexts, and (5) BF16 frozen MoE weight bandwidth and host-syncing routing offsets. Across eight implementation files (5,365 additions, 68 deletions, zero reference kit edits), we implemented:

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

### What the result covers

[Reference result](result.json) · 66 measured launches, 30 batch probes, two warm-ups. Throughput counts steps 6–25. The largest absolute step-1 loss shift was 0.366%. The largest absolute shift in mean loss for steps 2–25 was 0.296%. The optimizer stepped the same 240 tensors. Gradient values can differ. At 1024×1 the step-1 gradient norm changed from 0.789 to 0.552.

Peak allocation rose at seven shapes, by up to 89.35 GiB at 16384×1. At all three 49,152-token shapes it fell by 40.0–40.8 GiB. The 65,536-token capacity checks used random inputs in a separate two-step probe.

The mounted checkout lacked the two upstream skills symlinks. Their absence alone reproduces the recorded changes hash. Both remain intact in Git. The kit hashes matched and the checkout stayed fixed during measurement.

### Development evidence

The following previews each measured one launch per side. The same 4096×1 shape lets us compare throughput as the implementation evolved. Multiple changes landed together, so this progression cannot isolate a kernel's contribution.

| Commit | Change | Optimized tokens/s/GPU at 4096×1 |
|---|---|---:|
| 936e2821 | Fused residuals, SwiGLU, striped loss | 6,438 |
| 704eb241 | Batched attention, convolutions, selective checkpointing | 7,562 |
| 39be7df6 | MoE permutations and cached projections | 8,660 |
| b306d4dc | Relative attention and checkpoint replay | 9,875 |
| 0fa90e63 | Decoder CUDA graphs | 10,135 |
| c5d19213 | BF16 LoRA, gates, clipping and MoE checkpointing | 10,551 |
| e4c4d3df | CuTe near band and FA4 far split | 13,620 |
| 37ad905d | FP8 frozen experts | 14,132 |

The final three-repeat median at 4096×1 was 13,769.8 tokens/s/GPU. Commit ab14e1be tightened checkpointing above 36,000 tokens.

### Supporting experiments

- Inkling-2-Small EP4, ab14e1be, four B300s, one 25-step launch per side per point via the Halo recorder. Matching batch digests at 1024×1 (592.8 → 730.7 tokens/s/GPU, 1.233×) and 4096×1 (1,343.8 → 2,176.5, 1.620×, 2.81 GiB less per GPU).
- CPU16 custom paired timing on 20,000 FineWeb-Edu rows at 5228fc5a. Scalar map and filter → batched tokenization, 1,381.1 → 2,890.6 rows/s (2.093×), matching input ID digest. The two data files were unchanged through ab14e1be. The full kit tokenization row uses tokens/s.
- Pass 8a before the last checkpoint adjustment passed nine GPU checks and 159 CPU tests.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

Needs 1× NVIDIA B300 GPU (~2 minutes with inputs staged, estimated 6 minutes cold inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`). To reproduce the full 3-repeat, 12-point comparison (~4h43m on 1× B300):

```bash
python scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu --base d18283633f241412d888c2d9a3c3858698be38bd --repeats 3 --points all
```

## Platforms used

- **Modal (`modal.com`):** Executed all remote 1× B300, 4× B300, and 16× CPU profiling, microbenchmarks, parity/unit test suites, iterative `compare.py` previews, the official 3-repeat 12-point sweep (`ap-D6AyQaPDMbJO01urauNMtL`, 4h43m on 1× B300), and the 4× B300 `inkling2-small-sft-lora-ep4` modularity run (`ap-ctNGRYZ0dAGeDDLzrKOXgs`, 15m37s), using persistent Modal Volumes (`halo-hf-cache`) for pinned HF model snapshots and canonical datasets (total Modal compute ~\$118.32).

## What it builds on

- White Circle Halo v1.3.0 (`d18283633f241412d888c2d9a3c3858698be38bd`), FlashAttention-4 / CuTe-DSL SM100 (`flash_attn.cute`), DeepGEMM 2.8.2 (`deep_gemm`), Hugging Face `tokenizers` (`encode_batch_fast`), and `transformers 5.24.1` Inkling-2 modeling.

## Limits

- **Numerical disclosure:** Frozen MoE expert GEMMs in EP=1 LoRA SFT use DeepGEMM FP8 (E4M3, `1×128` act × `128×128` weight, FP32 accumulation; toggleable via `HALO_INKLING2_DEEPGEMM_MOE=off`), while all trainable LoRA weights, router, residuals, norms, convolutions, attention, and CE loss remain BF16/FP32. All official loss parity gates pass across all 3 repeats of all 12 points.
- **Hardware and scope** — B300 only. The SM100 attention fast path requires B×Q ≥ 2,048 and Q divisible by 256. Frozen expert FP8 eligibility is independent of those attention gates. Set the environment override before launch. The reference config disables saving. Full checkpoint export and resume after releasing BF16 expert storage remain untested.

- **CPU test warnings:** The 50 `os.fork()` `DeprecationWarning`s seen in Halo's upstream CPU data-prep tests originate in upstream Hugging Face `datasets` (`multiprocess/popen_fork.py:66`); our diff creates zero multiprocessing pools.

## Acknowledgment

- Rules read and accepted by: @ihansel, 2026-12-11

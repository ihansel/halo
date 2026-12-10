"""EP layers for Inkling 2 (Thinking Machines): sigmoid-routed fused experts, softcapped SwiGLU, no shared expert;
and Inkling-2-Mini, whose MoE block is a copy of Inkling 2's."""

from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.distributed.expert_parallel.moe_layer.frozen_banks import EPFrozenBankMixin
from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.kernels.inkling2_deepgemm_moe import (
    build_frozen_deepgemm_bank,
    deepgemm_frozen_moe_available,
    fused_deepgemm_frozen_moe,
)
from halo.models.families.inkling2 import _extract_softcap, _should_checkpoint_moe
from halo.models.moe.family_specs import INKLING2, INKLING2_LOOP


class EPInkling2MoELayer(EPFrozenBankMixin, EPGroupLimitedMoELayerBase):
    """``Inkling2TopKRouter`` selects top-k on ``sigmoid(logits)`` plus ``e_score_correction_bias``, renormalizes the
    unbiased scores and scales them by ``route_scale``: the group-limited template at one group. The expert activation
    takes gate and up together, so it is latched as the combine. Experts are bf16 parameters, or, under
    ``frozen_quantized_experts``, frozen banks in the release's NVFP4/MXFP8 layout."""

    HF_MODULE_NAMES = ("Inkling2SparseMoeBlock",)
    FAMILY = INKLING2
    _SHARED_EXPERT_REQUIRED = False
    # The router has no group limiting and always renormalizes; ``routed_scaling_factor`` stays required.
    _OPTIONAL_ROUTING_KNOBS = ("n_group", "num_group", "topk_group", "norm_topk_prob")

    def _router_logits(self, flat: torch.Tensor) -> torch.Tensor:
        """In fp32, as the upstream router; the weight is upcast too, since a loader may have cast it to the run
        dtype."""
        with torch.amp.autocast("cuda", enabled=False):
            return F.linear(self._router_input(flat).float(), self.gate.weight.float())

    def _adopt_expert_compute(self, original_layer: nn.Module, experts: nn.Module) -> None:
        """``Inkling2SoftcappedSwiGLU(gate, up)`` is the whole combine. The latch takes the bound ``forward``: assigning
        the module would register it as a submodule and leave the class-level ``None`` latch in place."""
        self.act_fn = experts.act_fn
        self._fused_glu_mul = experts.act_fn.forward

    def _expert_intermediate_width(self) -> int:
        bank = getattr(self, "_dg_frozen_bank", None)
        if bank is not None:
            return bank.I
        return super()._expert_intermediate_width()

    def _deepgemm_frozen_eligible(self, device: torch.device, dtype: torch.dtype, hidden: int, top_k: int) -> bool:
        mode = os.environ.get("HALO_INKLING2_DEEPGEMM_MOE", "fp8").strip().lower()
        if (
            mode not in ("fp8", "mxfp4")
            or self.ep_size != 1
            or self.expert_tp_size != 1
            or self.has_frozen_banks
            or bool(getattr(self, "_expert_lora_attrs", ()))
            or self._lowp is not None
            or self.fp32_experts
            or device.type != "cuda"
            or dtype != torch.bfloat16
            or not (1 <= top_k <= 16)
            or hidden % 128 != 0
            or not deepgemm_frozen_moe_available()
        ):
            return False
        w13 = getattr(self, "gate_up_proj", None)
        w2 = getattr(self, "down_proj", None)
        if (
            type(w13) is not nn.Parameter
            or type(w2) is not nn.Parameter
            or w13.requires_grad
            or w2.requires_grad
            or not w13.is_cuda
            or not w2.is_cuda
            or w13.dtype != torch.bfloat16
            or w2.dtype != torch.bfloat16
            or w13.dim() != 3
            or w2.dim() != 3
        ):
            return False
        E, H, two_I = w13.shape
        I = two_I // 2
        if E != self.experts_per_rank or H != hidden or two_I != 2 * I or I % 128 != 0 or w2.shape != (E, I, H):
            return False
        act_fn = getattr(self, "act_fn", None)
        return (
            _extract_softcap(getattr(act_fn, "gate_softcap", None)) is not None
            and _extract_softcap(getattr(act_fn, "up_softcap", None)) is not None
        )

    def _warm_expert_kernels(self, device: torch.device, dtype: torch.dtype, hidden: int, top_k: int) -> None:
        if not self._expert_kernels_warmed and self._deepgemm_frozen_eligible(device, dtype, hidden, top_k):
            # OPT-30 replaces BF16 F.grouped_mm + sort/permute kernels; skip their eager warmup.
            self._expert_kernels_warmed = True
            return
        super()._warm_expert_kernels(device, dtype, hidden, top_k)

    def _compute_experts_grouped(
        self,
        tokens: torch.Tensor,
        experts: torch.Tensor,
        weights: torch.Tensor,
        output_dtype: torch.dtype,
        *,
        recv_counts: tuple[int, ...] | None,
    ) -> torch.Tensor:
        bank = getattr(self, "_dg_frozen_bank", None)
        if bank is None and not torch.cuda.is_current_stream_capturing():
            if self._deepgemm_frozen_eligible(tokens.device, output_dtype, int(tokens.shape[-1]), int(experts.shape[1])):
                mode = os.environ.get("HALO_INKLING2_DEEPGEMM_MOE", "fp8").strip().lower()
                g_cap = _extract_softcap(self.act_fn.gate_softcap)
                u_cap = _extract_softcap(self.act_fn.up_softcap)
                bank = build_frozen_deepgemm_bank(
                    self,
                    g_cap,
                    u_cap,
                    mode=mode,
                    release_bf16=bool(self.training),
                    ekn_layout=True,
                )
                self._dg_frozen_bank = bank
        if bank is not None and tokens.is_cuda and tokens.dtype == torch.bfloat16 and output_dtype == torch.bfloat16:
            top_k = int(experts.shape[1])
            return fused_deepgemm_frozen_moe(
                tokens,
                experts,
                weights,
                bank,
                checkpoint=_should_checkpoint_moe(tokens, top_k, is_deepgemm=True),
            )
        return super()._compute_experts_grouped(tokens, experts, weights, output_dtype, recv_counts=recv_counts)


class EPInkling2LoopMoELayer(EPInkling2MoELayer):
    """Inkling-2-Mini's ``Inkling2LoopSparseMoeBlock``, a copy of Inkling 2's block. A looped layer's block runs once
    per pass, each call its own dispatch and combine, and under gradient checkpointing its own frame, which the
    recompute replays."""

    HF_MODULE_NAMES = ("Inkling2LoopSparseMoeBlock",)
    FAMILY = INKLING2_LOOP

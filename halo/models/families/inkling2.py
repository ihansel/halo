"""Inkling 2's patched forwards, on its classes and on Inkling-2-Mini's copies of them: the router and Mini's message
gates at the run dtype, the compact relative logits ``inkling2_relative_flex`` reads, short convolutions whose taps
stop at the start of each packed document, and the block and message attention residuals as plain matmuls."""

from __future__ import annotations

import functools
import gc
import math
import os
import weakref

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from transformers.modeling_outputs import CausalLMOutputWithPast

from halo.kernels.inkling2_deepgemm_moe import (
    build_frozen_deepgemm_bank,
    deepgemm_frozen_moe_available,
    fused_deepgemm_frozen_moe,
)
from halo.kernels.inkling2_flash_rel_attn import _active_replay_scope, wrap_checkpoint_with_attn_replay
from halo.kernels.inkling2_kernels import (
    fused_block_attention_residual,
    fused_dynamic_short_conv,
    fused_inkling2_softcapped_swiglu,
    fused_inkling2_striped_ce_loss,
    fused_l2_clip,
    fused_message_gate_blend,
    fused_message_gate_blend_packed,
    fused_message_gate_norm_cat,
    fused_moe_permute,
    fused_moe_unpermute_combine,
    fused_short_conv,
    fused_sigmoid_gate_mul,
)
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.param_roles import FP32_INTERLAYER_RESIDUAL_ATTR
from halo.models.segment_markers import positions_restart
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

# ``Inkling2TopKRouter``'s renormalization floor.
_TOPK_WEIGHT_NORM_EPS = 1e-20
# Kept for the parity tests: this module is the only one that replaces them.
UPSTREAM_GET_RELATIVE_DISTANCE = inkling2_modeling.get_relative_distance
UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD = inkling2_modeling.Inkling2BlockAttentionResidual.forward
UPSTREAM_LOOP_GET_RELATIVE_DISTANCE = inkling2_loop_modeling.get_relative_distance
UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual.forward

# Set on the forward's ``position_ids``: per kernel size, the convolution taps that cross a document start, and
# whether a row restarts.
_CROSSING_TAPS_ATTR = "_inkling2_crossing_taps"
_RESTARTS_ATTR = "_inkling2_restarts"


def _router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The upstream router matmuls fp32 hidden states against a weight transformers pins to fp32; the toolkit trains
    that weight at the run dtype (FSDP2 takes one dtype per shard group), so it is upcast at use."""
    flat = hidden_states.float().reshape(-1, self.hidden_dim)
    logits = F.linear(flat, self.weight.float())
    scores = self.score_fn(logits)
    indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS)
    return logits, weights * self.routed_scaling_factor, indices


def _norm_eps(norm_module: nn.Module) -> float:
    eps = getattr(norm_module, "variance_epsilon", None)
    if eps is None:
        eps = getattr(norm_module, "eps", 1e-6)
    return float(eps)


def _extract_softcap(obj) -> float | None:
    if isinstance(obj, (int, float)):
        return float(obj)
    for attr in ("cap", "softcap", "scale", "value", "threshold"):
        val = getattr(obj, attr, None)
        if isinstance(val, (int, float)):
            return float(val)
    return None


def _rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    eps = _norm_eps(self)
    w = self.weight
    shape = (hidden_states.shape[-1],)
    if w.dtype != hidden_states.dtype:
        return F.rms_norm(hidden_states.float(), shape, w.float(), eps).type_as(hidden_states)
    return F.rms_norm(hidden_states, shape, w, eps)


def _unweighted_rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(hidden_states, (hidden_states.shape[-1],), None, _norm_eps(self))


def _softcapped_swiglu_forward(upstream):
    def forward(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        if gate.is_cuda:
            g_cap = _extract_softcap(self.gate_softcap)
            u_cap = _extract_softcap(self.up_softcap)
            if g_cap is not None and u_cap is not None:
                return fused_inkling2_softcapped_swiglu(gate, up, g_cap, u_cap)
        return upstream(self, gate, up)

    return forward


def _block_attention_residual_forward(self, block_states, partial_block_states):
    """Each position's queries attend over its block states; fused in Triton on CUDA with zero ``[T, K, H]`` stack."""
    hidden_size = partial_block_states.shape[-1]
    n_queries = self.query.numel() // hidden_size
    if partial_block_states.is_cuda and (block_states.shape[-2] + 1) <= 16 and 1 <= n_queries <= 4:
        return fused_block_attention_residual(
            block_states, partial_block_states, self.query, eps=_norm_eps(self.norm)
        ).unbind(0)
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)
    queries = self.query.float().view(-1, hidden_size)
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return (weights.transpose(-1, -2) @ stacked_states).unbind(-2)


def _gate_projection(linear: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    """``linear`` through its own call, which FSDP2's unshard hooks and a PEFT adapter wrap, on input at its weight's
    dtype: fp32 where the run keeps the pin (fp32 masters), the run dtype where it casts it, which upstream's fp32
    input would not meet."""
    return linear(inputs.to(linear.weight.dtype)).float()


class _FusedFrozenMoECheckpoint(torch.autograd.Function):
    """OPT-28: MoE-only selective activation checkpointing for frozen experts.

    Saves only ``hidden_states`` (~150 MiB at 32k) instead of ``gate_up + expert_out`` (~2.4 GiB — 16x smaller!),
    allowing ALL 48 decoder layers to run with zero layer-level gradient checkpointing (zero attention/QKVO/conv/
    norm/MessageGate/BlockAttnRes recomputes) while keeping gradients bit-exact.
    """

    @staticmethod
    def forward(ctx, hidden_states, top_k_weights, perm32, inv_perm32, offs, w13, w2, top_k, apply_gate):
        with torch.no_grad():
            permuted = fused_moe_permute(hidden_states, perm32, inv_perm32, top_k)
            gate_up = torch._grouped_mm(permuted, w13.transpose(-2, -1), offs=offs)
            activated = apply_gate(gate_up)
            expert_out = torch._grouped_mm(activated, w2.transpose(-2, -1), offs=offs)
            out = fused_moe_unpermute_combine(expert_out, top_k_weights, inv_perm32, top_k)
        ctx.save_for_backward(hidden_states, top_k_weights, perm32, inv_perm32, offs, w13, w2)
        ctx.meta = (top_k, apply_gate)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        hidden_states, top_k_weights, perm32, inv_perm32, offs, w13, w2 = ctx.saved_tensors
        top_k, apply_gate = ctx.meta
        need_h, need_w = ctx.needs_input_grad[:2]
        if not (need_h or need_w):
            return (None,) * 9
        with torch.enable_grad():
            h_in = hidden_states.detach().requires_grad_(need_h)
            w_in = top_k_weights.detach().requires_grad_(need_w)
            permuted = fused_moe_permute(h_in, perm32, inv_perm32, top_k)
            gate_up = torch._grouped_mm(permuted, w13.transpose(-2, -1), offs=offs)
            activated = apply_gate(gate_up)
            expert_out = torch._grouped_mm(activated, w2.transpose(-2, -1), offs=offs)
            out = fused_moe_unpermute_combine(expert_out, w_in, inv_perm32, top_k)
            req = []
            if need_h:
                req.append(h_in)
            if need_w:
                req.append(w_in)
            grads = torch.autograd.grad(out, req, grad_out)
        it = iter(grads)
        dh = next(it) if need_h else None
        dw = next(it) if need_w else None
        return dh, dw, None, None, None, None, None, None, None


def _gpu_total_mem(dev_idx: int) -> int:
    total = _GPU_TOTAL_MEM_CACHE.get(dev_idx)
    if total is None:
        total = int(torch.cuda.get_device_properties(dev_idx).total_memory)
        _GPU_TOTAL_MEM_CACHE[dev_idx] = total
    return total


def _should_checkpoint_moe(hidden_states: torch.Tensor, top_k: int, *, is_deepgemm: bool = False) -> bool:
    """True when keeping MoE activations live would crowd VRAM for later layers."""
    if not torch.is_grad_enabled() or _active_replay_scope() is not None:
        return False
    if torch.distributed.is_available() and torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
        return False
    dev_idx = hidden_states.device.index
    total = _gpu_total_mem(dev_idx)
    tokens = int(hidden_states.shape[0])
    if is_deepgemm:
        # Fused DeepGEMM MoE saves ONLY (gate_up + expert_out) (~2.2x vs 3.5x BF16) and frees ~22.8 GiB base weights.
        if 48 * tokens * 155_000 + (48 << 30) < int(total * 0.89):
            return False
        moe_saved = int(2.2 * tokens * top_k * int(hidden_states.shape[1]) * hidden_states.element_size())
        reserve = tokens * 1_450_000 + (22 << 30)
        cap_frac = 0.82 if tokens > 36_000 else 0.89
        return torch.cuda.memory_allocated(dev_idx) + moe_saved + reserve >= int(total * cap_frac)
    # If all 48 fully-uncheckpointed layers fit comfortably (e.g. <=16k tokens on B300), never recompute MoE.
    if 48 * tokens * 205_000 + (75 << 30) < int(total * 0.90):
        return False
    # Full frozen-MoE saved set (permuted + gate_up + activated + expert_out) is ~3.5 * tokens * top_k * H * elem_size.
    moe_saved = int(3.5 * tokens * top_k * int(hidden_states.shape[1]) * hidden_states.element_size())
    # Reserve enough VRAM for all 48 non-MoE layer activations (~3.0 GiB/layer at 32k) so zero layers fall back to layer-GC.
    reserve = tokens * 4_600_000 + (28 << 30)
    return torch.cuda.memory_allocated(dev_idx) + moe_saved + reserve >= int(total * 0.90)


def _deepgemm_frozen_moe_mode() -> str:
    return os.environ.get("HALO_INKLING2_DEEPGEMM_MOE", "fp8").strip().lower()


def _maybe_get_deepgemm_bank(experts_mod: nn.Module, hidden_states: torch.Tensor, top_k_index: torch.Tensor):
    """Lazily build (once) and return ``FrozenDeepGEMMMoEBank`` for single-GPU frozen BF16 Inkling experts."""
    bank = getattr(experts_mod, "_dg_frozen_bank", None)
    if bank is not None:
        return bank
    mode = _deepgemm_frozen_moe_mode()
    if mode not in ("fp8", "mxfp4") or not deepgemm_frozen_moe_available():
        return None
    if torch.cuda.is_current_stream_capturing():
        return None
    if torch.distributed.is_available() and torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
        return None
    cfg = getattr(experts_mod, "config", None)
    if cfg is not None and getattr(cfg, "_experts_implementation", None) == "eager":
        return None
    if (
        not hidden_states.is_cuda
        or hidden_states.dim() != 2
        or hidden_states.shape[0] <= 0
        or hidden_states.dtype != torch.bfloat16
        or top_k_index.dim() != 2
        or not (1 <= top_k_index.shape[1] <= 16)
        or not hasattr(experts_mod, "gate_up_proj")
        or not hasattr(experts_mod, "down_proj")
        or not hasattr(experts_mod, "act_fn")
    ):
        return None
    w13, w2 = experts_mod.gate_up_proj, experts_mod.down_proj
    if (
        type(w13) is not nn.Parameter
        or type(w2) is not nn.Parameter
        or w13.requires_grad
        or w2.requires_grad
        or not w13.is_cuda
        or not w2.is_cuda
        or w13.dim() != 3
        or w2.dim() != 3
        or w13.dtype != torch.bfloat16
        or w2.dtype != torch.bfloat16
        or w13.shape[0] != experts_mod.num_experts
        or w2.shape[0] != experts_mod.num_experts
    ):
        return None
    H = int(hidden_states.shape[1])
    I = int(w13.shape[1]) // 2
    if H % 128 != 0 or I % 128 != 0 or w13.shape[1] != 2 * I or w13.shape[2] != H or w2.shape[1] != H or w2.shape[2] != I:
        return None
    g_cap = _extract_softcap(getattr(experts_mod.act_fn, "gate_softcap", None))
    u_cap = _extract_softcap(getattr(experts_mod.act_fn, "up_softcap", None))
    if g_cap is None or u_cap is None:
        return None
    bank = build_frozen_deepgemm_bank(
        experts_mod,
        g_cap,
        u_cap,
        mode=mode,
        release_bf16=bool(experts_mod.training and torch.is_grad_enabled()),
    )
    experts_mod._dg_frozen_bank = bank
    return bank


def _experts_forward(upstream):
    """Fused zero-atomic permute + DeepGEMM FP8/MXFP4 (Blackwell) or BF16 ``_grouped_mm`` for frozen experts."""

    @functools.wraps(upstream)
    def forward(
        self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
    ) -> torch.Tensor:
        bank = _maybe_get_deepgemm_bank(self, hidden_states, top_k_index)
        if bank is not None and hidden_states.is_cuda and hidden_states.dim() == 2 and hidden_states.shape[0] > 0:
            top_k = int(top_k_index.shape[1])
            return fused_deepgemm_frozen_moe(
                hidden_states,
                top_k_index,
                top_k_weights,
                bank,
                checkpoint=_should_checkpoint_moe(hidden_states, top_k, is_deepgemm=True),
            )
        cfg = getattr(self, "config", None)
        if (
            hidden_states.is_cuda
            and hidden_states.dim() == 2
            and hidden_states.shape[0] > 0
            and hidden_states.dtype in (torch.bfloat16, torch.float16)
            and (cfg is None or getattr(cfg, "_experts_implementation", None) != "eager")
            and hasattr(self, "gate_up_proj")
            and hasattr(self, "down_proj")
            and hasattr(self, "_apply_gate")
            and self.gate_up_proj.is_cuda
            and self.down_proj.is_cuda
            and self.gate_up_proj.dim() == 3
            and self.down_proj.dim() == 3
            and self.gate_up_proj.dtype == hidden_states.dtype
            and self.down_proj.dtype == hidden_states.dtype
            and not self.gate_up_proj.requires_grad
            and not self.down_proj.requires_grad
            and top_k_index.dim() == 2
            and 1 <= top_k_index.shape[1] <= 16
            and hidden_states.shape[1] % 8 == 0
            and self.gate_up_proj.shape[1] % 16 == 0
            and self.gate_up_proj.shape[0] == self.num_experts
            and self.down_proj.shape[0] == self.num_experts
        ):
            top_k = int(top_k_index.shape[1])
            with torch.no_grad():
                sorted_e, perm = torch.sort(top_k_index.reshape(-1))
                expert_ids = getattr(self, "_expert_ids_cache", None)
                if (
                    expert_ids is None
                    or expert_ids.device != sorted_e.device
                    or expert_ids.dtype != sorted_e.dtype
                    or expert_ids.shape[0] != self.num_experts
                ):
                    expert_ids = torch.arange(self.num_experts, device=sorted_e.device, dtype=sorted_e.dtype)
                    self._expert_ids_cache = expert_ids
                offs = torch.searchsorted(sorted_e, expert_ids, right=True, out_int32=True)
                perm32 = perm.to(torch.int32)
                inv_perm32 = torch.empty_like(perm32)
                inv_perm32.scatter_(0, perm, torch.arange(perm.numel(), device=perm.device, dtype=torch.int32))
            if _should_checkpoint_moe(hidden_states, top_k):
                return _FusedFrozenMoECheckpoint.apply(
                    hidden_states,
                    top_k_weights,
                    perm32,
                    inv_perm32,
                    offs,
                    self.gate_up_proj,
                    self.down_proj,
                    top_k,
                    self._apply_gate,
                )
            permuted = fused_moe_permute(hidden_states, perm32, inv_perm32, top_k)
            gate_up = torch._grouped_mm(permuted, self.gate_up_proj.transpose(-2, -1), offs=offs)
            activated = self._apply_gate(gate_up)
            expert_out = torch._grouped_mm(activated, self.down_proj.transpose(-2, -1), offs=offs)
            return fused_moe_unpermute_combine(expert_out, top_k_weights, inv_perm32, top_k)
        return upstream(self, hidden_states, top_k_index, top_k_weights)

    return forward


def _message_gate_frozen_bf16_weights(self):
    """Cache BF16 down_proj and concatenated (forget, message) weights when all three MessageGate linears are frozen."""
    dp, fp, mp = self.down_proj, self.forget_gate_proj, self.message_gate_proj
    if type(dp) is not nn.Linear or type(fp) is not nn.Linear or type(mp) is not nn.Linear:
        return None
    wd, wf, wm = dp.weight, fp.weight, mp.weight
    bd, bf, bm = dp.bias, fp.bias, mp.bias
    if wd.requires_grad or wf.requires_grad or wm.requires_grad:
        return None
    if (bd is not None and bd.requires_grad) or (bf is not None and bf.requires_grad) or (bm is not None and bm.requires_grad):
        return None
    if (bf is None) != (bm is None):
        return None
    key = (
        wd.data_ptr(),
        wd._version,
        wf.data_ptr(),
        wf._version,
        wm.data_ptr(),
        wm._version,
        bd.data_ptr() if bd is not None else 0,
        bd._version if bd is not None else 0,
        bf.data_ptr() if bf is not None else 0,
        bf._version if bf is not None else 0,
        bm.data_ptr() if bm is not None else 0,
        bm._version if bm is not None else 0,
    )
    cached = getattr(self, "_mg_bf16_cache", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    w_d = wd.to(torch.bfloat16)
    b_d = bd.to(torch.bfloat16) if bd is not None else None
    w_fg = torch.cat((wf, wm), dim=0).to(torch.bfloat16)
    b_fg = torch.cat((bf, bm), dim=0).to(torch.bfloat16) if bf is not None else None
    packed = (w_d, b_d, w_fg, b_fg)
    self._mg_bf16_cache = (key, packed)
    return packed


def _fused_fg_linear(self, gate_hidden: torch.Tensor) -> torch.Tensor | None:
    """Combine ``forget_gate_proj`` + ``message_gate_proj`` into one ``F.linear`` when both are plain ``nn.Linear``."""
    fp, mp = self.forget_gate_proj, self.message_gate_proj
    if type(fp) is not nn.Linear or type(mp) is not nn.Linear:
        return None
    wf, wm = fp.weight, mp.weight
    if wf.dtype != wm.dtype or (fp.bias is None) != (mp.bias is None):
        return None
    bf, bm = fp.bias, mp.bias
    inp = gate_hidden.to(wf.dtype)
    if not (wf.requires_grad or wm.requires_grad or (bf is not None and (bf.requires_grad or bm.requires_grad))):
        key = (
            wf.data_ptr(),
            wf._version,
            wm.data_ptr(),
            wm._version,
            bf.data_ptr() if bf is not None else 0,
            bf._version if bf is not None else 0,
            bm.data_ptr() if bm is not None else 0,
            bm._version if bm is not None else 0,
        )
        cached = getattr(self, "_fg_cat_cache", None)
        if cached is not None and cached[0] == key:
            w_cat, b_cat = cached[1], cached[2]
        else:
            w_cat = torch.cat((wf, wm), dim=0)
            b_cat = torch.cat((bf, bm), dim=0) if bf is not None else None
            self._fg_cat_cache = (key, w_cat, b_cat)
    else:
        w_cat = torch.cat((wf, wm), dim=0)
        b_cat = torch.cat((bf, bm), dim=0) if bf is not None else None
    return F.linear(inp, w_cat, b_cat)


def _message_gate_forward(self, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    """Inkling-2-Mini's ``(1 - forget) * hidden + gain * message``, fused in Triton on CUDA."""
    if hidden_states.is_cuda:
        bf16_packed = _message_gate_frozen_bf16_weights(self)
        if bf16_packed is not None:
            w_d, b_d, w_fg, b_fg = bf16_packed
            gate_in = fused_message_gate_norm_cat(
                hidden_states, message, eps=_norm_eps(self.norm), out_dtype=torch.bfloat16
            )
            gate_hidden = F.linear(gate_in, w_d, b_d)
            fg_logits = F.linear(gate_hidden, w_fg, b_fg)
            return fused_message_gate_blend_packed(hidden_states, message, fg_logits)
        gate_in = fused_message_gate_norm_cat(
            hidden_states, message, eps=_norm_eps(self.norm), out_dtype=self.down_proj.weight.dtype
        )
        gate_hidden = self.down_proj(gate_in)
        fg_logits = _fused_fg_linear(self, gate_hidden)
        if fg_logits is not None:
            return fused_message_gate_blend_packed(hidden_states, message, fg_logits)
        f_logits = self.forget_gate_proj(gate_hidden.to(self.forget_gate_proj.weight.dtype))
        m_logits = self.message_gate_proj(gate_hidden.to(self.message_gate_proj.weight.dtype))
        return fused_message_gate_blend(hidden_states, message, f_logits, m_logits)
    hidden_states, message = hidden_states.float(), message.float()
    gate_hidden_states = torch.cat([self.norm(hidden_states), self.norm(message)], dim=-1)
    gate_hidden_states = self.down_proj(gate_hidden_states.to(self.down_proj.weight.dtype)).float()
    forget_gate = torch.tanh(_gate_projection(self.forget_gate_proj, gate_hidden_states))
    message_gate = torch.tanh(_gate_projection(self.message_gate_proj, gate_hidden_states))
    return (1 - forget_gate) * hidden_states + message_gate * message


def _message_attention_residual_forward(self, block_states, partial_block_states, loop_layer_idx):
    """Inkling-2-Mini's messages: four queries attend over the previous pass's block states, fused in Triton on CUDA."""
    queries = self.query[loop_layer_idx]
    if partial_block_states.is_cuda and (block_states.shape[-2] + 1) <= 16 and queries.shape[0] <= 4:
        return fused_block_attention_residual(
            block_states, partial_block_states, queries, eps=_norm_eps(self.norm)
        ).movedim(0, -2)
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)
    hidden_size = stacked_states.shape[-1]
    queries = queries.float()
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked_states


_HARMLESS_LM_KWARGS = frozenset(
    {
        "pixel_values",
        "cache",
        "past_key_values",
        "cache_position",
        "output_router_logits",
        "output_attentions",
        "output_hidden_states",
        "return_dict",
    }
)
_TEXT_TOWER_GRAPH_STATE: weakref.WeakKeyDictionary[nn.Module, dict] = weakref.WeakKeyDictionary()


class _GraphedTextTower(nn.Module):
    """Thin capture wrapper exposing the text tower's Parameters to ``make_graphed_callables``."""

    def __init__(self, tower: nn.Module, pos_ids: torch.Tensor):
        super().__init__()
        self.tower = tower
        self.pos_ids = pos_ids

    def forward(self, embeds: torch.Tensor) -> torch.Tensor:
        return self.tower(
            inputs_embeds=embeds,
            position_ids=self.pos_ids,
            use_cache=False,
            return_dict=True,
        ).last_hidden_state


def _evict_text_tower_graph(model_lm: nn.Module) -> None:
    """Release any captured text-tower CUDA Graph and its private memory pool when switching to an ungraphed path."""
    state = _TEXT_TOWER_GRAPH_STATE.pop(model_lm, None)
    if state is not None and state.get("graphed") is not None:
        torch.cuda.synchronize()
        state.clear()
        del state
        gc.collect()
        torch.cuda.empty_cache()


def _try_graphed_text_tower(
    model_lm: nn.Module,
    input_ids: torch.Tensor | None,
    attention_mask: torch.Tensor | None,
    position_ids: torch.Tensor | None,
    inputs_embeds: torch.Tensor | None,
    kwargs: dict,
) -> torch.Tensor | None:
    """Capture & replay the full uncheckpointed text decoder on small single-GPU uniform batches (B*S <= 4096)."""
    if (
        input_ids is None
        or inputs_embeds is not None
        or not input_ids.is_cuda
        or input_ids.dim() != 2
        or not torch.is_grad_enabled()
        or not model_lm.training
    ):
        _evict_text_tower_graph(model_lm)
        return None
    if torch.distributed.is_available() and torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
        _evict_text_tower_graph(model_lm)
        return None
    if any(k not in _HARMLESS_LM_KWARGS for k in kwargs) or kwargs.get("cache_position") is not None:
        _evict_text_tower_graph(model_lm)
        return None
    B, S = int(input_ids.shape[0]), int(input_ids.shape[1])
    if S < 128 or S > 8192 or (B * S) > 8192:
        _evict_text_tower_graph(model_lm)
        return None
    lm = getattr(model_lm.model, "language_model", None)
    if lm is None and hasattr(model_lm.model, "layers"):
        lm = model_lm.model
    embed = model_lm.get_input_embeddings() if hasattr(model_lm, "get_input_embeddings") else None
    if lm is None or embed is None or not hasattr(lm, "layers"):
        _evict_text_tower_graph(model_lm)
        return None
    if attention_mask is not None:
        if attention_mask.dim() != 2 or not bool(attention_mask.bool().all()):
            _evict_text_tower_graph(model_lm)
            return None
    dev = input_ids.device
    dev_idx = dev.index
    pos_expected = torch.arange(S, device=dev, dtype=torch.long).unsqueeze(0)
    if position_ids is not None:
        if position_ids.dim() != 2 or position_ids.shape[-1] != S or not bool((position_ids == pos_expected).all()):
            _evict_text_tower_graph(model_lm)
            return None

    trainable_sig = tuple((p.data_ptr(), p.shape, p.dtype) for p in lm.parameters() if p.requires_grad)
    if not trainable_sig:
        _evict_text_tower_graph(model_lm)
        return None
    emb = embed(input_ids)
    key = (B, S, dev_idx, emb.dtype, emb.requires_grad, trainable_sig)
    state = _TEXT_TOWER_GRAPH_STATE.get(model_lm)
    if state is None or state["key"] != key:
        _evict_text_tower_graph(model_lm)
        # Run first invocation of this shape eagerly so all lazy caches & Triton JITs warm before capture.
        _TEXT_TOWER_GRAPH_STATE[model_lm] = {"key": key, "graphed": None, "failed": False}
        return None
    if state["failed"]:
        return None
    graphed = state["graphed"]
    if graphed is None:
        total = _gpu_total_mem(dev_idx)
        if torch.cuda.memory_allocated(dev_idx) + (B * S) * 15_000_000 + (32 << 30) >= int(total * 0.88):
            state["failed"] = True
            return None
        setattr(pos_expected, _RESTARTS_ATTR, False)
        setattr(pos_expected, "_inkling2_flex_restarts", False)
        prev_gc = [getattr(layer, "gradient_checkpointing", False) for layer in lm.layers]
        try:
            for layer in lm.layers:
                if hasattr(layer, "gradient_checkpointing"):
                    layer.gradient_checkpointing = False
            # Release cached eager activations & replaced BF16 MoE weights back to CUDA before private graph pool alloc.
            torch.cuda.empty_cache()
            wrap = _GraphedTextTower(lm, pos_expected)
            sample = emb.detach().clone().requires_grad_(emb.requires_grad)
            graphed = torch.cuda.make_graphed_callables(wrap, (sample,), num_warmup_iters=3)
            state["graphed"] = graphed
            state["wrap"] = wrap
        except Exception:
            state["failed"] = True
            gc.collect()
            torch.cuda.empty_cache()
            return None
        finally:
            for layer, flag in zip(lm.layers, prev_gc):
                if hasattr(layer, "gradient_checkpointing"):
                    layer.gradient_checkpointing = flag
    return graphed(emb)


def _striped_lm_forward(upstream):
    """Fused striped BF16 softcap+vocab-cut cross-entropy on CUDA training forwards without materializing logits."""

    @functools.wraps(upstream)
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs,
    ):
        shift_labels = kwargs.get("shift_labels")
        has_labels = labels is not None or shift_labels is not None
        pixel_values = kwargs.get("pixel_values")
        cache = kwargs.get("cache") or kwargs.get("past_key_values")
        use_fast = (
            self.training
            and has_labels
            and not use_cache
            and cache is None
            and pixel_values is None
            and logits_to_keep == 0
            and not kwargs.get("output_router_logits", False)
            and not kwargs.get("output_attentions", False)
            and not kwargs.get("output_hidden_states", False)
            and kwargs.get("return_dict", True) is not False
            and getattr(self.lm_head, "bias", None) is None
            and self.lm_head.weight.is_cuda
            and self.lm_head.weight.dtype == torch.bfloat16
        )
        if not use_fast:
            return upstream(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                logits_to_keep=logits_to_keep,
                **kwargs,
            )

        num_items_in_batch = kwargs.pop("num_items_in_batch", None)
        kwargs.pop("shift_labels", None)
        last_hidden = _try_graphed_text_tower(
            self, input_ids, attention_mask, position_ids, inputs_embeds, kwargs
        )
        if last_hidden is None:
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                inputs_embeds=inputs_embeds,
                use_cache=False,
                **kwargs,
            )
            last_hidden = outputs.last_hidden_state
        text_cfg = getattr(self.config, "text_config", self.config)
        loss = fused_inkling2_striped_ce_loss(
            last_hidden,
            self.lm_head.weight,
            labels=labels,
            shift_labels=shift_labels,
            softcap=getattr(text_cfg, "final_logit_softcapping", None),
            unpadded_vocab_size=getattr(text_cfg, "unpadded_vocab_size", None),
            num_items_in_batch=num_items_in_batch,
        )
        return CausalLMOutputWithPast(loss=loss, logits=None)

    return forward


def _relative_distance_forward(upstream):
    """Without a cache, every layer's distance is ``arange(q)[:, None] - arange(q)[None, :]``, which the model builds
    as two dense int64 ``[q_len, q_len]`` matrices held through the decoder loop (16 GiB at 32,768 tokens) while
    ``inkling2_relative_flex`` reads only their shape. Here it is a zero-stride view of that shape, and the eager bias
    rebuilds the values for its own layer."""

    @functools.wraps(upstream)
    def get_relative_distance(inputs_embeds, cache, is_sliding):
        if cache is not None:
            return upstream(inputs_embeds, cache, is_sliding)
        q_len = inputs_embeds.shape[1]
        return torch.zeros((), dtype=torch.long, device=inputs_embeds.device).expand(q_len, q_len)

    return get_relative_distance


def _relative_position_bias_forward(upstream):
    """Under ``inkling2_relative_flex``, the ``[batch, heads, q_len, rel_extent]`` logits in place of the dense
    ``[batch, heads, q_len, kv_len]`` bias the eager path adds."""

    def forward(self, hidden_states, relative_distance, position_ids):
        # A KV-cache decode step has fewer queries than keys and runs the eager attention.
        q_len, kv_len = relative_distance.shape[-2:]
        if not getattr(self, "emits_compact_logits", False) or q_len != kv_len:
            if relative_distance.stride() == (0, 0):  # get_relative_distance's stand-in for an uncached forward
                positions = torch.arange(q_len, device=relative_distance.device)
                relative_distance = positions[:, None] - positions[None, :]
            return upstream(self, hidden_states, relative_distance, position_ids)
        relative_states = self.linear(hidden_states).view(*hidden_states.shape[:-1], self.num_heads, -1)
        relative_states = self.norm(relative_states, position_ids)
        if (
            relative_states.is_cuda
            and relative_states.dtype in (torch.bfloat16, torch.float16)
            and self.proj.is_cuda
            and self.proj.dtype == relative_states.dtype
            and not self.proj.requires_grad
            and self.proj.dim() == 2
            and self.proj.shape[0] <= 32
            and self.proj.shape[1] >= 64
        ):
            setattr(relative_states, "_inkling2_rpb_proj", self.proj)
            return relative_states
        # relative_states: [batch, q_len, num_heads, d_rel] -> [batch, num_heads, q_len, rel_extent]
        return (relative_states @ self.proj).transpose(1, 2)

    return forward


def _decoder_layer_forward(upstream):
    """Sets what the layer's patched modules read for this call: whether the relative logits stay compact, and on each
    short convolution the ``position_ids`` of a full-sequence forward (None under a KV cache). Set per layer call, so
    a gradient-checkpoint recompute, which calls the layer again, sets it too, as does each pass of a looped layer."""

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        attention = self.self_attn
        attention.relative_position_bias.emits_compact_logits = (
            attention.config._attn_implementation == INKLING2_RELATIVE_FLEX
        )
        positions = kwargs.get("position_ids") if kwargs.get("cache") is None else None
        convolutions = (
            attention.k_proj.sconv,
            attention.v_proj.sconv,
            self.post_attention_convolution,
            self.post_mlp_convolution,
        )
        for convolution in convolutions:
            convolution.document_positions = positions
        try:
            return upstream(self, *args, **kwargs)
        finally:
            for convolution in convolutions:
                convolution.document_positions = None

    return forward


def crossing_taps(position_ids: torch.Tensor, kernel_size: int) -> tuple[tuple[int, torch.Tensor], ...]:
    """Per lag, the tokens of a one-row ``position_ids`` whose tap at that lag reaches into the previous document:
    ``position < lag <= token index``. Empty on a row holding one document."""
    cache = getattr(position_ids, _CROSSING_TAPS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _CROSSING_TAPS_ATTR, cache)
    if kernel_size not in cache:
        positions = position_ids[0]
        index = torch.arange(positions.shape[0], device=positions.device)
        taps = []
        for lag in range(1, kernel_size):
            tokens = torch.nonzero((positions < lag) & (index >= lag)).squeeze(-1)
            if tokens.numel():
                taps.append((lag, tokens))
        cache[kernel_size] = tuple(taps)
    return cache[kernel_size]


def _has_restart(position_ids: torch.Tensor) -> bool:
    restarts = getattr(position_ids, _RESTARTS_ATTR, None)
    if restarts is None:
        restarts = positions_restart(position_ids)
        setattr(position_ids, _RESTARTS_ATTR, restarts)
    return restarts


def _layer_crossing_taps(convolution, hidden_states: torch.Tensor) -> tuple[tuple[int, torch.Tensor], ...]:
    positions = getattr(convolution, "document_positions", None)
    if positions is None or positions.dim() != 2:
        return ()
    if positions.shape[0] != 1:
        if _has_restart(positions):
            raise ValueError(
                f"position_ids of shape {tuple(positions.shape)} restart inside a row: the short convolutions stop "
                "their taps at document starts on one [1, N] row only; packed documents run as one [1, N] row."
            )
        return ()
    taps = crossing_taps(positions, convolution.conv_kernel_size)
    if taps and hidden_states.shape[0] != 1:
        raise ValueError(
            f"A batch of {hidden_states.shape[0]} rows shares one position_ids row that restarts; packed documents "
            "run as one [1, N] row."
        )
    return taps


_ALL_VALID_MASK_ATTR = "_inkling2_conv_mask_all_valid"


def _conv_mask_is_noop(conv_mask: torch.Tensor | None) -> bool:
    if conv_mask is None:
        return True
    cached = getattr(conv_mask, _ALL_VALID_MASK_ATTR, None)
    if cached is None:
        cached = bool(conv_mask.bool().all())
        setattr(conv_mask, _ALL_VALID_MASK_ATTR, cached)
    return cached


def _cached_short_conv_w_flip(module: nn.Module, weight: torch.Tensor, kernel_size: int) -> torch.Tensor | None:
    if weight.requires_grad:
        return None
    key = (weight.data_ptr(), weight._version, kernel_size)
    cached = getattr(module, "_sconv_w_flip_cache", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    w_flip = weight.reshape(weight.shape[0], kernel_size).float().t().flip(0).contiguous()
    module._sconv_w_flip_cache = (key, w_flip)
    return w_flip


def _short_convolution_forward(upstream):
    """Fused zero-transpose Triton short convolution on CUDA (packed & unpacked); CPU/cache/masked fallback."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input=None, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        kernel_size = self.conv_kernel_size
        if (
            cache is None
            and _conv_mask_is_noop(conv_mask)
            and hidden_states.is_cuda
            and type(self.conv1d) is nn.Conv1d
            and (kernel_size <= 4 or not self.conv1d.weight.requires_grad)
        ):
            positions = self.document_positions[0] if taps else None
            w_flip_cached = _cached_short_conv_w_flip(self, self.conv1d.weight, kernel_size)
            return fused_short_conv(
                hidden_states,
                self.conv1d.weight,
                self.conv1d.bias,
                kernel_size=kernel_size,
                positions=positions,
                w_flip_cached=w_flip_cached,
            )
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        input_dtype = hidden_states.dtype
        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        weight = self.conv1d.weight.squeeze(1)
        out = inkling2_modeling.causal_conv1d_fn(context, weight, self.conv1d.bias)
        # Output t sums weight[:, K - 1 - lag] * x[t - lag]; remove the terms whose source token is another document's.
        for lag, tokens in taps:
            leaked = weight[:, kernel_size - 1 - lag, None] * context[0][:, tokens - lag]
            out = out.index_add(-1, tokens, -leaked.to(out.dtype).unsqueeze(0))
        out = (out.transpose(1, 2) + residual) / math.sqrt(kernel_size + 1)
        return out.to(input_dtype)

    return forward


def _dynamic_short_convolution_forward(upstream):
    """Fused zero-unfold Triton dynamic short convolution on CUDA (packed & unpacked); CPU/cache/masked fallback."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        kernel_size = self.conv_kernel_size
        head_dim = hidden_states.shape[-1] // self.num_heads
        if (
            cache is None
            and _conv_mask_is_noop(conv_mask)
            and hidden_states.is_cuda
            and head_dim <= 512
            and (kernel_size <= 4 or not self.static_weight.requires_grad)
        ):
            dynamic_weights = self.weight_proj(dynamic_input)
            positions = self.document_positions[0] if taps else None
            return fused_dynamic_short_conv(
                hidden_states,
                dynamic_weights,
                self.static_weight,
                num_heads=self.num_heads,
                kernel_size=kernel_size,
                positions=positions,
            )
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        input_dtype = hidden_states.dtype
        batch_size, seq_len, hidden_size = hidden_states.shape
        dynamic_weights = self.weight_proj(dynamic_input).float()
        dynamic_weights = dynamic_weights.view(batch_size, seq_len, self.num_heads, 1, kernel_size)
        weights = self.static_weight.float().T.view(self.num_heads, -1, kernel_size) + dynamic_weights
        # The tap at lag l reads the token l back, which is in this token's document only while l <= its position.
        positions = self.document_positions[0]
        reach = positions[:, None] >= torch.arange(kernel_size, device=positions.device)
        weights = weights * reach[None, :, None, None, :]

        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        context = F.pad(context, (kernel_size - 1, 0))
        windows = context.unfold(-1, kernel_size, 1).flip(-1).transpose(1, 2)
        windows = windows.reshape(batch_size, seq_len, self.num_heads, -1, kernel_size)
        out = (windows * weights).sum(-1).reshape(batch_size, seq_len, hidden_size)
        return ((out + residual) / math.sqrt(2 * kernel_size + 1)).to(input_dtype)

    return forward


def _gated_output_projection_forward(upstream):
    """OPT-26: Fused sigmoid gate multiply inside ``Inkling2*GatedOutputProjection``."""

    @functools.wraps(upstream)
    def forward(self, attn_output: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        if attn_output.is_cuda and attn_output.dtype in (torch.bfloat16, torch.float16):
            gate_logits = self.gate_proj(hidden_states)
            if gate_logits.dtype == attn_output.dtype:
                return self.linear(fused_sigmoid_gate_mul(attn_output, gate_logits))
        return upstream(self, attn_output, hidden_states)

    return forward


def _l2_clip_forward(upstream):
    """OPT-27: Fused Triton ``Inkling2*L2Clip``."""

    @functools.wraps(upstream)
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if (
            hidden_states.is_cuda
            and hidden_states.dtype in (torch.bfloat16, torch.float16)
            and hidden_states.shape[-1] <= 256
        ):
            return fused_l2_clip(hidden_states, None, self.threshold)
        return upstream(self, hidden_states)

    return forward


def _scaled_l2_clip_forward(upstream):
    """OPT-27: Fused Triton ``Inkling2*ScaledL2Clip``."""

    @functools.wraps(upstream)
    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor | None = None) -> torch.Tensor:
        if (
            hidden_states.is_cuda
            and hidden_states.dtype in (torch.bfloat16, torch.float16)
            and hidden_states.shape[-1] <= 256
            and self.scale.is_cuda
            and self.scale.dim() == 2
            and hidden_states.shape[-2:] == self.scale.shape
        ):
            return fused_l2_clip(hidden_states, self.scale, self.threshold)
        return upstream(self, hidden_states, position_ids)

    return forward


def _patch_peft_lora_bf16() -> None:
    """OPT-25: Cast tiny FP32 LoRA A/B weights to BF16/FP16 instead of copying giant activations to FP32 SIMT SGEMMs."""
    try:
        import peft.tuners.lora.layer as peft_lora
    except Exception:
        return
    orig_fwd = peft_lora.Linear.forward
    if getattr(orig_fwd, "_inkling2_bf16_lora", False):
        return

    @functools.wraps(orig_fwd)
    def forward(self, x: torch.Tensor, *args, **kwargs):
        if (
            not args
            and not kwargs
            and not self.disable_adapters
            and not self.merged
            and x.is_cuda
            and x.numel() > 0
            and x.dtype in (torch.bfloat16, torch.float16)
            and len(self.active_adapters) == 1
        ):
            active = self.active_adapters[0]
            if active in self.lora_A and active not in self.lora_variant:
                lora_a = self.lora_A[active]
                lora_b = self.lora_B[active]
                dropout = self.lora_dropout[active]
                if (
                    type(self.base_layer) is nn.Linear
                    and type(lora_a) is nn.Linear
                    and type(lora_b) is nn.Linear
                    and lora_a.bias is None
                    and lora_b.bias is None
                    and type(dropout) is nn.Identity
                    and lora_a.weight.dtype == torch.float32
                    and lora_b.weight.dtype == torch.float32
                    and not lora_a._forward_hooks
                    and not lora_b._forward_hooks
                    and not lora_a._backward_hooks
                    and not lora_b._backward_hooks
                ):
                    x2d = x.reshape(-1, x.shape[-1])
                    result = self.base_layer(x2d)
                    if result.dtype == x.dtype:
                        scaling = self.scaling[active]
                        a_w = lora_a.weight.to(x.dtype)
                        b_w = (lora_b.weight * scaling).to(x.dtype)
                        low = F.linear(x2d, a_w)
                        result.addmm_(low, b_w.t())
                        return result.view(*x.shape[:-1], result.shape[-1])
        return orig_fwd(self, x, *args, **kwargs)

    forward._inkling2_bf16_lora = True
    peft_lora.Linear.forward = forward


_GPU_TOTAL_MEM_CACHE: dict[int, int] = {}


def _should_skip_gc(args: tuple, kwargs: dict) -> bool:
    """Skip gradient checkpointing on single-GPU CUDA layers while ample live VRAM headroom remains.

    With OPT-16 (zero persistent position_bias) + OPT-28 (MoE-only self-checkpointing), each uncheckpointed
    layer consumes ~1.5 GiB at 32k (~2.25 GiB at 4kx12), allowing all 48 layers to skip layer-level GC on B300.
    """
    if not torch.is_grad_enabled():
        return False
    if torch.distributed.is_available() and torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
        return False
    hidden = args[0] if args else kwargs.get("hidden_states")
    if not isinstance(hidden, torch.Tensor) or not hidden.is_cuda or hidden.dim() < 2:
        return False
    dev_idx = hidden.device.index
    total = _gpu_total_mem(dev_idx)
    tokens = int(hidden.shape[0] * hidden.shape[1])
    if tokens > 36_000:
        # Reserve extra headroom for SM100 near-band pb_bhq + dpb_bhq (4.5 GiB at 49k tok) and full-attn FA4 splits.
        usable = int(total * 0.78)
        needed = torch.cuda.memory_allocated(dev_idx) + tokens * 800_000 + (34 << 30)
    else:
        usable = int(total * 0.88)
        needed = torch.cuda.memory_allocated(dev_idx) + tokens * 500_000 + (26 << 30)
    return needed < usable


def _wrap_selective_gc(layer_cls: type) -> None:
    """Toggle ``self.gradient_checkpointing`` around ``__call__`` so ``layer_cls.forward`` stays
    ``GradientCheckpointingLayer``'s outermost checkpoint wrapper. Checkpointed layers wrap their
    checkpoint function with an attention-replay scope so ``OPT-16`` skips forward recompute."""
    orig_call = layer_cls.__call__

    @functools.wraps(orig_call)
    def __call__(self, *args, **kwargs):
        if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
            if _should_skip_gc(args, kwargs):
                self.gradient_checkpointing = False
                try:
                    return orig_call(self, *args, **kwargs)
                finally:
                    self.gradient_checkpointing = True
            prev_gc_func = getattr(self, "_gradient_checkpointing_func", None)
            if prev_gc_func is not None:
                self._gradient_checkpointing_func = wrap_checkpoint_with_attn_replay(prev_gc_func)
                try:
                    return orig_call(self, *args, **kwargs)
                finally:
                    self._gradient_checkpointing_func = prev_gc_func
        return orig_call(self, *args, **kwargs)

    layer_cls.__call__ = __call__


_CONVOLUTION_PARAMETERS = ("self", "hidden_states", "dynamic_input", "cache", "conv_mask", "cache_offset", "kwargs")


def _patch_module(modeling, prefix: str, decoder_layers: tuple[str, ...]) -> None:
    """One modeling module's copies of the Inkling 2 classes, ``prefix`` naming them (``Inkling2``, ``Inkling2Loop``)."""

    def cls(name: str):
        return getattr(modeling, f"{prefix}{name}")

    router = cls("TopKRouter")
    if router.forward is _router_forward:
        return
    upstream = {
        "relative_distance": modeling.get_relative_distance,
        "relative_position_bias": cls("RelativePositionBias").forward,
        "short_convolution": cls("ShortConvolution").forward,
        "dynamic_short_convolution": cls("DynamicShortConvolution").forward,
    }
    verify_upstream_parameters(router.forward, ("self", "hidden_states"), "_router_forward")
    verify_upstream_parameters(
        upstream["relative_distance"], ("inputs_embeds", "cache", "is_sliding"), "_relative_distance_forward"
    )
    verify_upstream_parameters(
        upstream["relative_position_bias"],
        ("self", "hidden_states", "relative_distance", "position_ids"),
        "_relative_position_bias_forward",
    )
    verify_upstream_parameters(upstream["short_convolution"], _CONVOLUTION_PARAMETERS, "_short_convolution_forward")
    verify_upstream_parameters(
        upstream["dynamic_short_convolution"], _CONVOLUTION_PARAMETERS, "_dynamic_short_convolution_forward"
    )
    verify_upstream_parameters(
        cls("BlockAttentionResidual").forward,
        ("self", "block_states", "partial_block_states"),
        "_block_attention_residual_forward",
    )
    patch_layer_forward(router, _router_forward)
    modeling.get_relative_distance = _relative_distance_forward(upstream["relative_distance"])
    patch_layer_forward(cls("BlockAttentionResidual"), _block_attention_residual_forward)
    patch_layer_forward(cls("RMSNorm"), _rms_norm_forward)
    if hasattr(modeling, f"{prefix}UnweightedRMSNorm"):
        patch_layer_forward(cls("UnweightedRMSNorm"), _unweighted_rms_norm_forward)
    if hasattr(modeling, f"{prefix}SoftcappedSwiGLU"):
        swiglu_cls = cls("SoftcappedSwiGLU")
        patch_layer_forward(swiglu_cls, _softcapped_swiglu_forward(swiglu_cls.forward))
    if hasattr(modeling, f"{prefix}Experts"):
        experts_cls = cls("Experts")
        patch_layer_forward(experts_cls, _experts_forward(experts_cls.forward))
    if hasattr(modeling, f"{prefix}GatedOutputProjection"):
        gout_cls = cls("GatedOutputProjection")
        patch_layer_forward(gout_cls, _gated_output_projection_forward(gout_cls.forward))
    if hasattr(modeling, f"{prefix}L2Clip"):
        l2_cls = cls("L2Clip")
        patch_layer_forward(l2_cls, _l2_clip_forward(l2_cls.forward))
    if hasattr(modeling, f"{prefix}ScaledL2Clip"):
        sl2_cls = cls("ScaledL2Clip")
        patch_layer_forward(sl2_cls, _scaled_l2_clip_forward(sl2_cls.forward))
    for lm_name in ("ForCausalLM", "ForConditionalGeneration"):
        if hasattr(modeling, f"{prefix}{lm_name}"):
            lm_cls = cls(lm_name)
            patch_layer_forward(lm_cls, _striped_lm_forward(lm_cls.forward))
    patch_layer_forward(
        cls("RelativePositionBias"), _relative_position_bias_forward(upstream["relative_position_bias"])
    )
    patch_layer_forward(cls("ShortConvolution"), _short_convolution_forward(upstream["short_convolution"]))
    patch_layer_forward(
        cls("DynamicShortConvolution"), _dynamic_short_convolution_forward(upstream["dynamic_short_convolution"])
    )
    for name in decoder_layers:
        layer = cls(name)
        patch_layer_forward(layer, _decoder_layer_forward(layer.forward))
        _wrap_selective_gc(layer)


def apply_inkling2_patches() -> None:
    """Inkling 2's and Inkling-2-Mini's modules, each patched once."""
    _patch_peft_lora_bf16()
    _patch_module(inkling2_modeling, "Inkling2", ("SlidingDecoderLayer", "FullDecoderLayer"))
    message_residual = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual
    message_gate = inkling2_loop_modeling.Inkling2LoopMessageGate
    if message_residual.forward is not _message_attention_residual_forward:
        verify_upstream_parameters(
            message_residual.forward,
            ("self", "block_states", "partial_block_states", "loop_layer_idx"),
            "_message_attention_residual_forward",
        )
        verify_upstream_parameters(message_gate.forward, ("self", "hidden_states", "message"), "_message_gate_forward")
    _patch_module(
        inkling2_loop_modeling,
        "Inkling2Loop",
        ("SlidingDecoderLayer", "FullDecoderLayer", "SlidingLoopDecoderLayer", "FullLoopDecoderLayer"),
    )
    if message_residual.forward is not _message_attention_residual_forward:
        patch_layer_forward(message_residual, _message_attention_residual_forward)
        patch_layer_forward(message_gate, _message_gate_forward)
    # A later pass hands each looped layer its messages as an fp32 positional input, which one process keeps fp32. The
    # FSDP2 wrap's forward-input cast would round them to the run dtype at every looped layer, so it is left off.
    for name in ("SlidingLoopDecoderLayer", "FullLoopDecoderLayer"):
        setattr(getattr(inkling2_loop_modeling, f"Inkling2Loop{name}"), FP32_INTERLAYER_RESIDUAL_ATTR, True)

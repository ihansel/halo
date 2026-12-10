"""Fused Triton kernels for Inkling 2 and Inkling-2-Mini (``inkling2`` & ``inkling2_loop``).

Eliminates eager FP32 materializations and kernel-launch overhead across:
  1. Softcapped SwiGLU (``Inkling2SoftcappedSwiGLU`` / ``Inkling2LoopSoftcappedSwiGLU``)
  2. Block & Message Attention Residuals (``Q in {1, 2, 3, 4}``, zero ``[T, K, H]`` HBM stack)
  3. Looped Cross-Pass MessageGate (fused dual unweighted RMSNorm+cat & dual-tanh blend, separate or packed)
  4. Striped BF16 Softcap + Vocab-Cut Fused Linear Cross-Entropy (active-token filtered, skips dW when frozen)
  5. FlexAttention Sink-Scale + Transpose (eliminates 6 eager kernels and FP32 save)
  6. Zero-Unfold Dynamic Short Convolution & Zero-Transpose Static Short Convolution (packed & unpacked)
  7. Zero-Atomic MoE Permute-Gather & Weighted Unpermute-Combine (eliminates index / index_put_ / FP32 mul)
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh as _libdevice_tanh


# =============================================================================
# 1. Fused Softcapped SwiGLU (OPT-01)
# =============================================================================


@triton.jit(do_not_specialize=["n_rows"])
def _softcapped_swiglu_fwd_kernel(
    gate_ptr,
    up_ptr,
    out_ptr,
    n_rows,
    width,
    stride_g_row,
    stride_u_row,
    stride_o_row,
    gate_cap,
    inv_gate_cap,
    up_cap,
    inv_up_cap,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        g = tl.load(gate_ptr + row * stride_g_row + cols, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(up_ptr + row * stride_u_row + cols, mask=mask, other=0.0).to(tl.float32)
        out = (gate_cap * _libdevice_tanh(g * inv_gate_cap)) * tl.sigmoid(g) * (up_cap * _libdevice_tanh(u * inv_up_cap))
        tl.store(out_ptr + row * stride_o_row + cols, out, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _softcapped_swiglu_bwd_kernel(
    gate_ptr,
    up_ptr,
    dout_ptr,
    dgate_ptr,
    dup_ptr,
    n_rows,
    width,
    stride_g_row,
    stride_u_row,
    stride_do_row,
    stride_dg_row,
    stride_du_row,
    gate_cap,
    inv_gate_cap,
    up_cap,
    inv_up_cap,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        g = tl.load(gate_ptr + row * stride_g_row + cols, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(up_ptr + row * stride_u_row + cols, mask=mask, other=0.0).to(tl.float32)
        dout = tl.load(dout_ptr + row * stride_do_row + cols, mask=mask, other=0.0).to(tl.float32)
        t_g = _libdevice_tanh(g * inv_gate_cap)
        t_u = _libdevice_tanh(u * inv_up_cap)
        sig = tl.sigmoid(g)
        g_cap = gate_cap * t_g
        u_cap = up_cap * t_u
        act_g = g_cap * sig
        dact_dg = sig * ((1.0 - t_g * t_g) + g_cap * (1.0 - sig))
        tl.store(dgate_ptr + row * stride_dg_row + cols, dout * u_cap * dact_dg, mask=mask)
        tl.store(dup_ptr + row * stride_du_row + cols, dout * act_g * (1.0 - t_u * t_u), mask=mask)


class _FusedSoftcappedSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
        orig_shape = gate.shape
        width = orig_shape[-1]
        # Accept contiguous or row-strided (e.g. gate_up.chunk(2, dim=-1)) without copying!
        g2d = gate.reshape(-1, width)
        u2d = up.reshape(-1, width)
        if g2d.stride(-1) != 1:
            g2d = g2d.contiguous()
        if u2d.stride(-1) != 1:
            u2d = u2d.contiguous()
        n_rows = g2d.shape[0]
        out = torch.empty((n_rows, width), device=g2d.device, dtype=g2d.dtype)
        if n_rows > 0:
            rows_per_cta = 4
            block_m = 512 if width >= 512 else triton.next_power_of_2(width)
            grid = (triton.cdiv(n_rows, rows_per_cta), triton.cdiv(width, block_m))
            _softcapped_swiglu_fwd_kernel[grid](
                g2d,
                u2d,
                out,
                n_rows,
                width,
                g2d.stride(0),
                u2d.stride(0),
                out.stride(0),
                gate_cap,
                1.0 / gate_cap,
                up_cap,
                1.0 / up_cap,
                BLOCK_M=block_m,
                ROWS=rows_per_cta,
                num_warps=4,
                num_stages=2,
            )
        ctx.save_for_backward(g2d, u2d)
        ctx.meta = (orig_shape, gate_cap, up_cap)
        return out.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        g2d, u2d = ctx.saved_tensors
        orig_shape, gate_cap, up_cap = ctx.meta
        width = orig_shape[-1]
        do2d = grad_out.reshape(-1, width)
        if do2d.stride(-1) != 1:
            do2d = do2d.contiguous()
        n_rows = g2d.shape[0]
        dg = torch.empty((n_rows, width), device=g2d.device, dtype=g2d.dtype)
        du = torch.empty((n_rows, width), device=u2d.device, dtype=u2d.dtype)
        if n_rows > 0:
            rows_per_cta = 4
            block_m = 512 if width >= 512 else triton.next_power_of_2(width)
            grid = (triton.cdiv(n_rows, rows_per_cta), triton.cdiv(width, block_m))
            _softcapped_swiglu_bwd_kernel[grid](
                g2d,
                u2d,
                do2d,
                dg,
                du,
                n_rows,
                width,
                g2d.stride(0),
                u2d.stride(0),
                do2d.stride(0),
                dg.stride(0),
                du.stride(0),
                gate_cap,
                1.0 / gate_cap,
                up_cap,
                1.0 / up_cap,
                BLOCK_M=block_m,
                ROWS=rows_per_cta,
                num_warps=4,
                num_stages=2,
            )
        return dg.view(orig_shape), du.view(orig_shape), None, None


def fused_inkling2_softcapped_swiglu(
    gate: torch.Tensor, up: torch.Tensor, gate_cap: float, up_cap: float
) -> torch.Tensor:
    return _FusedSoftcappedSwiGLU.apply(gate, up, float(gate_cap), float(up_cap))


# =============================================================================
# 2. Fused Block & Message Attention Residual (OPT-02, Q in {1, 2, 3, 4})
# =============================================================================


@triton.jit(do_not_specialize=["n_tokens"])
def _block_res_fwd_stats_kernel(
    blocks_ptr,
    partial_ptr,
    query_ptr,
    inv_rms_ptr,
    logits_ptr,
    weights_ptr,
    n_tokens,
    B_FIN: tl.constexpr,
    K: tl.constexpr,
    Q: tl.constexpr,
    H: tl.constexpr,
    EPS: tl.constexpr,
    INV_SQRT_H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    if t >= n_tokens:
        return
    inv_h = 1.0 / H
    for k in tl.static_range(K):
        sq_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        dot0 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        dot1 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        dot2 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        dot3 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for h0 in range(0, H, BLOCK_H):
            hs = h0 + tl.arange(0, BLOCK_H)
            mask = hs < H
            if k < B_FIN:
                x = tl.load(blocks_ptr + (t * B_FIN + k) * H + hs, mask=mask, other=0.0).to(tl.float32)
            else:
                x = tl.load(partial_ptr + t * H + hs, mask=mask, other=0.0).to(tl.float32)
            sq_acc += x * x
            dot0 += x * tl.load(query_ptr + 0 * H + hs, mask=mask, other=0.0).to(tl.float32)
            if Q > 1:
                dot1 += x * tl.load(query_ptr + 1 * H + hs, mask=mask, other=0.0).to(tl.float32)
            if Q > 2:
                dot2 += x * tl.load(query_ptr + 2 * H + hs, mask=mask, other=0.0).to(tl.float32)
            if Q > 3:
                dot3 += x * tl.load(query_ptr + 3 * H + hs, mask=mask, other=0.0).to(tl.float32)
        r = tl.rsqrt(tl.sum(sq_acc, axis=0) * inv_h + EPS)
        tl.store(inv_rms_ptr + t * K + k, r)
        scale = r * INV_SQRT_H
        tl.store(logits_ptr + (t * K + k) * Q + 0, tl.sum(dot0, axis=0) * scale)
        if Q > 1:
            tl.store(logits_ptr + (t * K + k) * Q + 1, tl.sum(dot1, axis=0) * scale)
        if Q > 2:
            tl.store(logits_ptr + (t * K + k) * Q + 2, tl.sum(dot2, axis=0) * scale)
        if Q > 3:
            tl.store(logits_ptr + (t * K + k) * Q + 3, tl.sum(dot3, axis=0) * scale)

    ks = tl.arange(0, 16)
    k_mask = ks < K
    for q in tl.static_range(Q):
        z = tl.load(logits_ptr + (t * K + ks) * Q + q, mask=k_mask, other=-float("inf"))
        z_max = tl.max(z, axis=0)
        ex = tl.where(k_mask, tl.exp(z - z_max), 0.0)
        w = ex / tl.sum(ex, axis=0)
        tl.store(weights_ptr + (t * K + ks) * Q + q, w, mask=k_mask)


@triton.jit(do_not_specialize=["n_tokens"])
def _block_res_fwd_out_kernel(
    blocks_ptr,
    partial_ptr,
    inv_rms_ptr,
    weights_ptr,
    out_ptr,
    n_tokens,
    B_FIN: tl.constexpr,
    K: tl.constexpr,
    Q: tl.constexpr,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    if t >= n_tokens:
        return
    hs = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = hs < H
    acc0 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc3 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for k in tl.static_range(K):
        r = tl.load(inv_rms_ptr + t * K + k)
        if k < B_FIN:
            x = tl.load(blocks_ptr + (t * B_FIN + k) * H + hs, mask=mask, other=0.0).to(tl.float32)
        else:
            x = tl.load(partial_ptr + t * H + hs, mask=mask, other=0.0).to(tl.float32)
        acc0 += (tl.load(weights_ptr + (t * K + k) * Q + 0) * r) * x
        if Q > 1:
            acc1 += (tl.load(weights_ptr + (t * K + k) * Q + 1) * r) * x
        if Q > 2:
            acc2 += (tl.load(weights_ptr + (t * K + k) * Q + 2) * r) * x
        if Q > 3:
            acc3 += (tl.load(weights_ptr + (t * K + k) * Q + 3) * r) * x
    tl.store(out_ptr + (0 * n_tokens + t) * H + hs, acc0, mask=mask)
    if Q > 1:
        tl.store(out_ptr + (1 * n_tokens + t) * H + hs, acc1, mask=mask)
    if Q > 2:
        tl.store(out_ptr + (2 * n_tokens + t) * H + hs, acc2, mask=mask)
    if Q > 3:
        tl.store(out_ptr + (3 * n_tokens + t) * H + hs, acc3, mask=mask)


@triton.jit(do_not_specialize=["n_tokens"])
def _block_res_bwd_scalars_kernel(
    blocks_ptr,
    partial_ptr,
    dout_ptr,
    inv_rms_ptr,
    logits_ptr,
    weights_ptr,
    gz_ptr,
    ck_ptr,
    n_tokens,
    B_FIN: tl.constexpr,
    K: tl.constexpr,
    Q: tl.constexpr,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    if t >= n_tokens:
        return
    for k in tl.static_range(K):
        r = tl.load(inv_rms_ptr + t * K + k)
        d0 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        d1 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        d2 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        d3 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for h0 in range(0, H, BLOCK_H):
            hs = h0 + tl.arange(0, BLOCK_H)
            mask = hs < H
            if k < B_FIN:
                x = tl.load(blocks_ptr + (t * B_FIN + k) * H + hs, mask=mask, other=0.0).to(tl.float32)
            else:
                x = tl.load(partial_ptr + t * H + hs, mask=mask, other=0.0).to(tl.float32)
            d0 += tl.load(dout_ptr + (0 * n_tokens + t) * H + hs, mask=mask, other=0.0).to(tl.float32) * x
            if Q > 1:
                d1 += tl.load(dout_ptr + (1 * n_tokens + t) * H + hs, mask=mask, other=0.0).to(tl.float32) * x
            if Q > 2:
                d2 += tl.load(dout_ptr + (2 * n_tokens + t) * H + hs, mask=mask, other=0.0).to(tl.float32) * x
            if Q > 3:
                d3 += tl.load(dout_ptr + (3 * n_tokens + t) * H + hs, mask=mask, other=0.0).to(tl.float32) * x
        tl.store(gz_ptr + (t * K + k) * Q + 0, tl.sum(d0, axis=0) * r)
        if Q > 1:
            tl.store(gz_ptr + (t * K + k) * Q + 1, tl.sum(d1, axis=0) * r)
        if Q > 2:
            tl.store(gz_ptr + (t * K + k) * Q + 2, tl.sum(d2, axis=0) * r)
        if Q > 3:
            tl.store(gz_ptr + (t * K + k) * Q + 3, tl.sum(d3, axis=0) * r)

    ks = tl.arange(0, 16)
    k_mask = ks < K
    ck = tl.zeros((16,), dtype=tl.float32)
    for q in tl.static_range(Q):
        w = tl.load(weights_ptr + (t * K + ks) * Q + q, mask=k_mask, other=0.0)
        gw = tl.load(gz_ptr + (t * K + ks) * Q + q, mask=k_mask, other=0.0)
        z = tl.load(logits_ptr + (t * K + ks) * Q + q, mask=k_mask, other=0.0)
        gz = w * (gw - tl.sum(w * gw, axis=0))
        tl.store(gz_ptr + (t * K + ks) * Q + q, gz, mask=k_mask)
        ck += w * gw + gz * z
    tl.store(ck_ptr + t * K + ks, ck * (1.0 / H), mask=k_mask)


@triton.jit(do_not_specialize=["n_tokens"])
def _block_res_bwd_dx_dq_kernel(
    blocks_ptr,
    partial_ptr,
    query_ptr,
    dout_ptr,
    inv_rms_ptr,
    weights_ptr,
    gz_ptr,
    ck_ptr,
    dblocks_ptr,
    dpartial_ptr,
    dq_part_ptr,
    n_tokens,
    B_FIN: tl.constexpr,
    K: tl.constexpr,
    Q: tl.constexpr,
    H: tl.constexpr,
    INV_SQRT_H: tl.constexpr,
    NEED_Q: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    g_id = tl.program_id(0).to(tl.int64)
    n_groups = tl.num_programs(0).to(tl.int64)
    hs = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = hs < H

    q0 = tl.load(query_ptr + 0 * H + hs, mask=mask, other=0.0).to(tl.float32)
    q1 = tl.load(query_ptr + 1 * H + hs, mask=mask, other=0.0).to(tl.float32) if Q > 1 else tl.zeros((BLOCK_H,), dtype=tl.float32)
    q2 = tl.load(query_ptr + 2 * H + hs, mask=mask, other=0.0).to(tl.float32) if Q > 2 else tl.zeros((BLOCK_H,), dtype=tl.float32)
    q3 = tl.load(query_ptr + 3 * H + hs, mask=mask, other=0.0).to(tl.float32) if Q > 3 else tl.zeros((BLOCK_H,), dtype=tl.float32)

    dq0 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    dq1 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    dq2 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    dq3 = tl.zeros((BLOCK_H,), dtype=tl.float32)

    t = g_id
    while t < n_tokens:
        do0 = tl.load(dout_ptr + (0 * n_tokens + t) * H + hs, mask=mask, other=0.0).to(tl.float32)
        do1 = tl.load(dout_ptr + (1 * n_tokens + t) * H + hs, mask=mask, other=0.0).to(tl.float32) if Q > 1 else tl.zeros((BLOCK_H,), dtype=tl.float32)
        do2 = tl.load(dout_ptr + (2 * n_tokens + t) * H + hs, mask=mask, other=0.0).to(tl.float32) if Q > 2 else tl.zeros((BLOCK_H,), dtype=tl.float32)
        do3 = tl.load(dout_ptr + (3 * n_tokens + t) * H + hs, mask=mask, other=0.0).to(tl.float32) if Q > 3 else tl.zeros((BLOCK_H,), dtype=tl.float32)

        for k in tl.static_range(K):
            r = tl.load(inv_rms_ptr + t * K + k)
            ck = tl.load(ck_ptr + t * K + k)
            if k < B_FIN:
                x = tl.load(blocks_ptr + (t * B_FIN + k) * H + hs, mask=mask, other=0.0).to(tl.float32)
            else:
                x = tl.load(partial_ptr + t * H + hs, mask=mask, other=0.0).to(tl.float32)

            w0 = tl.load(weights_ptr + (t * K + k) * Q + 0)
            gz0 = tl.load(gz_ptr + (t * K + k) * Q + 0) * INV_SQRT_H
            gxhat = w0 * do0 + gz0 * q0
            if NEED_Q:
                dq0 += (gz0 * r) * x
            if Q > 1:
                w1 = tl.load(weights_ptr + (t * K + k) * Q + 1)
                gz1 = tl.load(gz_ptr + (t * K + k) * Q + 1) * INV_SQRT_H
                gxhat += w1 * do1 + gz1 * q1
                if NEED_Q:
                    dq1 += (gz1 * r) * x
            if Q > 2:
                w2 = tl.load(weights_ptr + (t * K + k) * Q + 2)
                gz2 = tl.load(gz_ptr + (t * K + k) * Q + 2) * INV_SQRT_H
                gxhat += w2 * do2 + gz2 * q2
                if NEED_Q:
                    dq2 += (gz2 * r) * x
            if Q > 3:
                w3 = tl.load(weights_ptr + (t * K + k) * Q + 3)
                gz3 = tl.load(gz_ptr + (t * K + k) * Q + 3) * INV_SQRT_H
                gxhat += w3 * do3 + gz3 * q3
                if NEED_Q:
                    dq3 += (gz3 * r) * x

            dx = r * gxhat - (ck * r * r) * x
            if k < B_FIN:
                tl.store(dblocks_ptr + (t * B_FIN + k) * H + hs, dx, mask=mask)
            else:
                tl.store(dpartial_ptr + t * H + hs, dx, mask=mask)
        t += n_groups

    if NEED_Q:
        tl.store(dq_part_ptr + (g_id * Q + 0) * H + hs, dq0, mask=mask)
        if Q > 1:
            tl.store(dq_part_ptr + (g_id * Q + 1) * H + hs, dq1, mask=mask)
        if Q > 2:
            tl.store(dq_part_ptr + (g_id * Q + 2) * H + hs, dq2, mask=mask)
        if Q > 3:
            tl.store(dq_part_ptr + (g_id * Q + 3) * H + hs, dq3, mask=mask)


class _FusedBlockAttentionResidual(torch.autograd.Function):
    @staticmethod
    def forward(ctx, block_states: torch.Tensor, partial_block_states: torch.Tensor, query: torch.Tensor, eps: float):
        lead_shape = partial_block_states.shape[:-1]
        H = partial_block_states.shape[-1]
        B_fin = block_states.shape[-2]
        K = B_fin + 1
        q_2d = query.float().contiguous().view(-1, H)
        Q = q_2d.shape[0]
        blocks_3d = block_states.contiguous().view(-1, B_fin, H)
        partial_2d = partial_block_states.contiguous().view(-1, H)
        T = partial_2d.shape[0]
        device = partial_2d.device

        inv_rms = torch.empty((T, K), device=device, dtype=torch.float32)
        logits = torch.empty((T, K, Q), device=device, dtype=torch.float32)
        weights = torch.empty((T, K, Q), device=device, dtype=torch.float32)
        out = torch.empty((Q, T, H), device=device, dtype=torch.float32)

        inv_sqrt_h = 1.0 / math.sqrt(H)
        stats_block_h = 512 if H >= 512 else triton.next_power_of_2(H)
        _block_res_fwd_stats_kernel[(T,)](
            blocks_3d,
            partial_2d,
            q_2d,
            inv_rms,
            logits,
            weights,
            T,
            B_FIN=B_fin,
            K=K,
            Q=Q,
            H=H,
            EPS=eps,
            INV_SQRT_H=inv_sqrt_h,
            BLOCK_H=stats_block_h,
            num_warps=4,
        )
        out_block_h = 256 if (H % 256 == 0) else 512
        _block_res_fwd_out_kernel[(T, triton.cdiv(H, out_block_h))](
            blocks_3d,
            partial_2d,
            inv_rms,
            weights,
            out,
            T,
            B_FIN=B_fin,
            K=K,
            Q=Q,
            H=H,
            BLOCK_H=out_block_h,
            num_warps=4,
        )
        ctx.save_for_backward(blocks_3d, partial_2d, q_2d, inv_rms, logits, weights)
        ctx.meta = (lead_shape, block_states.shape, query.shape, query.dtype, B_fin, K, Q, H, inv_sqrt_h)
        return out.view(Q, *lead_shape, H)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        blocks_3d, partial_2d, q_2d, inv_rms, logits, weights = ctx.saved_tensors
        lead_shape, blocks_shape, query_shape, query_dtype, B_fin, K, Q, H, inv_sqrt_h = ctx.meta
        T = partial_2d.shape[0]
        device = partial_2d.device
        need_q = bool(ctx.needs_input_grad[2])

        dout = grad_out.float().contiguous().view(Q, T, H)
        gz = torch.empty((T, K, Q), device=device, dtype=torch.float32)
        ck = torch.empty((T, K), device=device, dtype=torch.float32)
        stats_block_h = 512 if H >= 512 else triton.next_power_of_2(H)
        _block_res_bwd_scalars_kernel[(T,)](
            blocks_3d,
            partial_2d,
            dout,
            inv_rms,
            logits,
            weights,
            gz,
            ck,
            T,
            B_FIN=B_fin,
            K=K,
            Q=Q,
            H=H,
            BLOCK_H=stats_block_h,
            num_warps=4,
        )
        dblocks = torch.empty_like(blocks_3d)
        dpartial = torch.empty_like(partial_2d)
        bwd_block_h = 256 if (H % 256 == 0) else 512
        n_col_tiles = triton.cdiv(H, bwd_block_h)
        n_groups = min(T, 64) if need_q else min(T, 256)
        dq_part = (
            torch.empty((n_groups, Q, H), device=device, dtype=torch.float32)
            if need_q
            else inv_rms  # unused dummy pointer
        )
        _block_res_bwd_dx_dq_kernel[(n_groups, n_col_tiles)](
            blocks_3d,
            partial_2d,
            q_2d,
            dout,
            inv_rms,
            weights,
            gz,
            ck,
            dblocks,
            dpartial,
            dq_part,
            T,
            B_FIN=B_fin,
            K=K,
            Q=Q,
            H=H,
            INV_SQRT_H=inv_sqrt_h,
            NEED_Q=need_q,
            BLOCK_H=bwd_block_h,
            num_warps=4,
        )
        dquery = dq_part.sum(dim=0).to(query_dtype).view(query_shape) if need_q else None
        return dblocks.view(blocks_shape), dpartial.view(*lead_shape, H), dquery, None


def fused_block_attention_residual(
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    query: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Returns stacked `[Q, *lead, H]` in fp32 (caller unbinds or permutes)."""
    return _FusedBlockAttentionResidual.apply(block_states, partial_block_states, query, float(eps))


# =============================================================================
# 3. Fused Looped MessageGate Kernels (OPT-05)
# =============================================================================


@triton.jit(do_not_specialize=["n_rows"])
def _dual_rmsnorm_cat_fwd_kernel(
    h_ptr,
    m_ptr,
    out_ptr,
    rh_ptr,
    rm_ptr,
    n_rows,
    H: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    inv_h = 1.0 / H
    sq_h = tl.zeros((BLOCK_H,), dtype=tl.float32)
    sq_m = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for h0 in range(0, H, BLOCK_H):
        hs = h0 + tl.arange(0, BLOCK_H)
        mask = hs < H
        hv = tl.load(h_ptr + row * H + hs, mask=mask, other=0.0).to(tl.float32)
        mv = tl.load(m_ptr + row * H + hs, mask=mask, other=0.0).to(tl.float32)
        sq_h += hv * hv
        sq_m += mv * mv
    rh = tl.rsqrt(tl.sum(sq_h, axis=0) * inv_h + EPS)
    rm = tl.rsqrt(tl.sum(sq_m, axis=0) * inv_h + EPS)
    tl.store(rh_ptr + row, rh)
    tl.store(rm_ptr + row, rm)
    out_base = out_ptr + row * (2 * H)
    for h0 in range(0, H, BLOCK_H):
        hs = h0 + tl.arange(0, BLOCK_H)
        mask = hs < H
        hv = tl.load(h_ptr + row * H + hs, mask=mask, other=0.0).to(tl.float32)
        mv = tl.load(m_ptr + row * H + hs, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_base + hs, hv * rh, mask=mask)
        tl.store(out_base + H + hs, mv * rm, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _dual_rmsnorm_cat_bwd_kernel(
    h_ptr,
    m_ptr,
    dout_ptr,
    rh_ptr,
    rm_ptr,
    dh_ptr,
    dm_ptr,
    n_rows,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    inv_h = 1.0 / H
    rh = tl.load(rh_ptr + row)
    rm = tl.load(rm_ptr + row)
    dout_base = dout_ptr + row * (2 * H)
    dot_h = tl.zeros((BLOCK_H,), dtype=tl.float32)
    dot_m = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for h0 in range(0, H, BLOCK_H):
        hs = h0 + tl.arange(0, BLOCK_H)
        mask = hs < H
        hv = tl.load(h_ptr + row * H + hs, mask=mask, other=0.0).to(tl.float32)
        mv = tl.load(m_ptr + row * H + hs, mask=mask, other=0.0).to(tl.float32)
        doh = tl.load(dout_base + hs, mask=mask, other=0.0).to(tl.float32)
        dom = tl.load(dout_base + H + hs, mask=mask, other=0.0).to(tl.float32)
        dot_h += doh * hv
        dot_m += dom * mv
    ch = tl.sum(dot_h, axis=0) * inv_h * rh * rh * rh
    cm = tl.sum(dot_m, axis=0) * inv_h * rm * rm * rm
    for h0 in range(0, H, BLOCK_H):
        hs = h0 + tl.arange(0, BLOCK_H)
        mask = hs < H
        hv = tl.load(h_ptr + row * H + hs, mask=mask, other=0.0).to(tl.float32)
        mv = tl.load(m_ptr + row * H + hs, mask=mask, other=0.0).to(tl.float32)
        doh = tl.load(dout_base + hs, mask=mask, other=0.0).to(tl.float32)
        dom = tl.load(dout_base + H + hs, mask=mask, other=0.0).to(tl.float32)
        tl.store(dh_ptr + row * H + hs, rh * doh - ch * hv, mask=mask)
        tl.store(dm_ptr + row * H + hs, rm * dom - cm * mv, mask=mask)


class _FusedDualRMSNormCat(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h: torch.Tensor, m: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
        lead = h.shape[:-1]
        H = h.shape[-1]
        h2d = h.contiguous().view(-1, H)
        m2d = m.contiguous().view(-1, H)
        n_rows = h2d.shape[0]
        out = torch.empty((n_rows, 2 * H), device=h.device, dtype=out_dtype)
        rh = torch.empty((n_rows,), device=h.device, dtype=torch.float32)
        rm = torch.empty((n_rows,), device=h.device, dtype=torch.float32)
        block_h = 512 if H >= 512 else triton.next_power_of_2(H)
        _dual_rmsnorm_cat_fwd_kernel[(n_rows,)](
            h2d, m2d, out, rh, rm, n_rows, H=H, EPS=eps, BLOCK_H=block_h, num_warps=4
        )
        ctx.save_for_backward(h2d, m2d, rh, rm)
        ctx.lead = lead
        ctx.H = H
        return out.view(*lead, 2 * H)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        h2d, m2d, rh, rm = ctx.saved_tensors
        H = ctx.H
        n_rows = h2d.shape[0]
        do2d = grad_out.contiguous().view(n_rows, 2 * H)
        dh = torch.empty_like(h2d)
        dm = torch.empty_like(m2d)
        block_h = 512 if H >= 512 else triton.next_power_of_2(H)
        _dual_rmsnorm_cat_bwd_kernel[(n_rows,)](
            h2d, m2d, do2d, rh, rm, dh, dm, n_rows, H=H, BLOCK_H=block_h, num_warps=4
        )
        return dh.view(*ctx.lead, H), dm.view(*ctx.lead, H), None, None


@triton.jit(do_not_specialize=["n_elem"])
def _message_gate_blend_fwd_kernel(h_ptr, m_ptr, f_ptr, g_ptr, out_ptr, n_elem, BLOCK: tl.constexpr):
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n_elem
    h = tl.load(h_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    f = _libdevice_tanh(tl.load(f_ptr + idx, mask=mask, other=0.0).to(tl.float32))
    g = _libdevice_tanh(tl.load(g_ptr + idx, mask=mask, other=0.0).to(tl.float32))
    tl.store(out_ptr + idx, (1.0 - f) * h + g * m, mask=mask)


@triton.jit(do_not_specialize=["n_elem"])
def _message_gate_blend_bwd_kernel(
    h_ptr, m_ptr, f_ptr, g_ptr, do_ptr, dh_ptr, dm_ptr, df_ptr, dg_ptr, n_elem, BLOCK: tl.constexpr
):
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n_elem
    h = tl.load(h_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    f = _libdevice_tanh(tl.load(f_ptr + idx, mask=mask, other=0.0).to(tl.float32))
    g = _libdevice_tanh(tl.load(g_ptr + idx, mask=mask, other=0.0).to(tl.float32))
    do = tl.load(do_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    tl.store(dh_ptr + idx, do * (1.0 - f), mask=mask)
    tl.store(dm_ptr + idx, do * g, mask=mask)
    tl.store(df_ptr + idx, -do * h * (1.0 - f * f), mask=mask)
    tl.store(dg_ptr + idx, do * m * (1.0 - g * g), mask=mask)


class _FusedMessageGateBlend(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h: torch.Tensor, m: torch.Tensor, f_logits: torch.Tensor, g_logits: torch.Tensor) -> torch.Tensor:
        hc = h.contiguous()
        mc = m.contiguous()
        fc = f_logits.contiguous()
        gc = g_logits.contiguous()
        out = torch.empty(hc.shape, device=hc.device, dtype=torch.float32)
        n_elem = hc.numel()
        if n_elem > 0:
            block = 1024
            _message_gate_blend_fwd_kernel[(triton.cdiv(n_elem, block),)](
                hc, mc, fc, gc, out, n_elem, BLOCK=block, num_warps=4
            )
        ctx.save_for_backward(hc, mc, fc, gc)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        hc, mc, fc, gc = ctx.saved_tensors
        doc = grad_out.contiguous()
        dh = torch.empty_like(hc)
        dm = torch.empty_like(mc)
        df = torch.empty_like(fc)
        dg = torch.empty_like(gc)
        n_elem = hc.numel()
        if n_elem > 0:
            block = 1024
            _message_gate_blend_bwd_kernel[(triton.cdiv(n_elem, block),)](
                hc, mc, fc, gc, doc, dh, dm, df, dg, n_elem, BLOCK=block, num_warps=4
            )
        return dh, dm, df, dg


def fused_message_gate_norm_cat(
    h: torch.Tensor, m: torch.Tensor, eps: float, out_dtype: torch.dtype
) -> torch.Tensor:
    return _FusedDualRMSNormCat.apply(h, m, float(eps), out_dtype)


def fused_message_gate_blend(
    h: torch.Tensor, m: torch.Tensor, f_logits: torch.Tensor, g_logits: torch.Tensor
) -> torch.Tensor:
    return _FusedMessageGateBlend.apply(h, m, f_logits, g_logits)


# =============================================================================
# 4. Striped BF16 Softcap + Vocab-Cut FLCE (OPT-03, active-token filtered)
# =============================================================================


@triton.jit
def _striped_ce_row_tile(
    raw,
    target,
    partial,
    target_z,
    lse,
    gain,
    grad,
    residual,
    start,
    width,
    tiles,
    scale,
    cap,
    ignored: tl.constexpr,
    CAPPED: tl.constexpr,
    BACKWARD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    idx = row * width + col
    x = tl.load(raw + idx, col < width, 0.0) * scale
    slope = 1.0
    if CAPPED:
        a = _libdevice_tanh(x / cap)
        x = cap * a
        slope = 1.0 - a * a
    y = tl.load(target + row)
    is_target = (start + col == y) & (col < width)
    if BACKWARD:
        prob = tl.exp(x - tl.load(lse + row))
        d = (prob - is_target.to(tl.float32)) * slope * scale * tl.load(gain)
        d = tl.where(y == ignored, 0.0, d)
        hi = d.to(tl.bfloat16)
        tl.store(grad + idx, hi, col < width)
        if (
            (y != ignored)
            & (y >= start + tile * BLOCK)
            & (y < start + tl.minimum((tile + 1) * BLOCK, width))
        ):
            tl.store(
                residual + row,
                tl.sum(tl.where(is_target, d - hi.to(tl.float32), 0.0), 0),
            )
    else:
        x = tl.where(col < width, x, -float("inf"))
        maximum = tl.max(x, 0)
        local_lse = maximum + tl.log(tl.sum(tl.exp(x - maximum), 0))
        tl.store(partial + row * tiles + start // BLOCK + tile, local_lse)
        if (
            (y != ignored)
            & (y >= start + tile * BLOCK)
            & (y < start + tl.minimum((tile + 1) * BLOCK, width))
        ):
            tl.store(target_z + row, tl.sum(tl.where(is_target, x, 0.0), 0))


@triton.jit
def _striped_ce_correct_target(
    target,
    residual,
    h,
    w,
    dh,
    dw,
    start,
    width,
    H: tl.constexpr,
    ignored: tl.constexpr,
    DH: tl.constexpr,
    DW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    y = tl.load(target + row)
    if (y != ignored) & (y >= start) & (y < start + width):
        col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        err = tl.load(residual + row)
        ix = (y - start) * H + col
        if DW:
            x = tl.load(h + row * H + col, col < H, 0.0).to(tl.float32)
            tl.atomic_add(dw + ix, err * x, mask=col < H, sem="relaxed")
        if DH:
            wk = tl.load(w + ix, col < H, 0.0).to(tl.float32)
            old = tl.load(dh + row * H + col, col < H, 0.0)
            tl.store(dh + row * H + col, old + err * wk, col < H)


class _StripedSoftcapCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, w, targets, vocab, scale, cap, ignored, stripe, denom_override):
        rows = h.size(0)
        tiles = triton.cdiv(vocab, 1024)
        part = h.new_empty((rows, tiles), dtype=torch.float32)
        target_z = h.new_zeros(rows, dtype=torch.float32)
        valid = targets != ignored
        denom = (
            denom_override.to(device=h.device, dtype=torch.float32)
            if isinstance(denom_override, torch.Tensor)
            else torch.tensor(float(denom_override), device=h.device, dtype=torch.float32)
            if denom_override is not None
            else valid.sum().clamp_min(1).float()
        )
        for start in range(0, vocab, stripe):
            ws = w[start : min(start + stripe, vocab)]
            raw = torch.mm(h, ws.T, out_dtype=torch.float32)
            _striped_ce_row_tile[(rows, triton.cdiv(len(ws), 1024))](
                raw,
                targets,
                part,
                target_z,
                target_z,
                denom,
                raw,
                target_z,
                start,
                len(ws),
                tiles,
                scale,
                cap or 1.0,
                ignored,
                bool(cap),
                False,
                1024,
            )
            del raw
        lse = torch.logsumexp(part, dim=1)
        ctx.save_for_backward(h, w, targets, lse, denom)
        ctx.options = (vocab, scale, cap, ignored, stripe)
        return (lse - target_z).masked_fill(~valid, 0.0).sum() / denom

    @staticmethod
    def backward(ctx, upstream):
        h, w, targets, lse, denom = ctx.saved_tensors
        vocab, scale, cap, ignored, stripe = ctx.options
        rows, hidden = h.shape
        gain = upstream / denom
        need_h, need_w = ctx.needs_input_grad[:2]
        dh = torch.zeros_like(h, dtype=torch.float32) if need_h else None
        dw = torch.empty_like(w) if need_w else None
        if need_w and vocab < len(w):
            dw[vocab:].zero_()
        residual = torch.empty_like(lse)
        for start in range(0, vocab, stripe):
            ws = w[start : min(start + stripe, vocab)]
            raw = torch.mm(h, ws.T, out_dtype=torch.float32)
            grad = torch.empty_like(raw, dtype=torch.bfloat16)
            _striped_ce_row_tile[(rows, triton.cdiv(len(ws), 1024))](
                raw,
                targets,
                lse,
                lse,
                lse,
                gain,
                grad,
                residual,
                start,
                len(ws),
                0,
                scale,
                cap or 1.0,
                ignored,
                bool(cap),
                True,
                1024,
            )
            del raw
            if need_h:
                torch.addmm(dh, grad, ws, out_dtype=torch.float32, out=dh)
            tile_dw = torch.mm(grad.T, h, out_dtype=torch.float32) if need_w else None
            _striped_ce_correct_target[(rows, triton.cdiv(hidden, 256))](
                targets,
                residual,
                h,
                ws,
                dh if need_h else residual,
                tile_dw if need_w else residual,
                start,
                len(ws),
                hidden,
                ignored,
                need_h,
                need_w,
                256,
            )
            if need_w:
                dw[start : start + len(ws)].copy_(tile_dw)
            del tile_dw, grad
        return (
            dh.to(h.dtype) if need_h else None,
            dw,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def fused_inkling2_striped_ce_loss(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    labels: torch.Tensor | None = None,
    *,
    shift_labels: torch.Tensor | None = None,
    softcap: float | None = None,
    unpadded_vocab_size: int | None = None,
    ignore_index: int = -100,
    num_items_in_batch: torch.Tensor | int | None = None,
    stripe: int = 8192,
) -> torch.Tensor:
    """Exact causal-LM cross-entropy with softcap + vocab cut, filtering ignored tokens before GEMM."""
    if shift_labels is None:
        assert labels is not None
        shift_hidden = hidden_states[..., :-1, :].reshape(-1, hidden_states.shape[-1])
        shift_targets = labels[..., 1:].reshape(-1)
    else:
        shift_hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
        shift_targets = shift_labels.reshape(-1)

    valid_idx = torch.nonzero(shift_targets != ignore_index, as_tuple=False).squeeze(-1)
    if valid_idx.numel() == 0:
        return hidden_states.sum() * 0.0

    active_h = shift_hidden.index_select(0, valid_idx).to(lm_head_weight.dtype).contiguous()
    active_y = shift_targets.index_select(0, valid_idx).contiguous()
    vocab = lm_head_weight.size(0) if unpadded_vocab_size is None else int(unpadded_vocab_size)
    return _StripedSoftcapCE.apply(
        active_h,
        lm_head_weight.contiguous(),
        active_y,
        vocab,
        1.0,
        float(softcap) if softcap and softcap > 0 else None,
        ignore_index,
        stripe,
        num_items_in_batch,
    )


# =============================================================================
# 5. Packed MessageGate Blend (paired with fused forget+message Linear)
# =============================================================================


@triton.jit(do_not_specialize=["n_rows"])
def _message_gate_blend_packed_fwd_kernel(
    h_ptr,
    m_ptr,
    fg_ptr,
    out_ptr,
    n_rows,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = col < H
    base = row * H + col
    fg_base = row * (2 * H) + col
    h = tl.load(h_ptr + base, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + base, mask=mask, other=0.0).to(tl.float32)
    f = _libdevice_tanh(tl.load(fg_ptr + fg_base, mask=mask, other=0.0).to(tl.float32))
    g = _libdevice_tanh(tl.load(fg_ptr + fg_base + H, mask=mask, other=0.0).to(tl.float32))
    tl.store(out_ptr + base, (1.0 - f) * h + g * m, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _message_gate_blend_packed_bwd_kernel(
    h_ptr,
    m_ptr,
    fg_ptr,
    do_ptr,
    dh_ptr,
    dm_ptr,
    dfg_ptr,
    n_rows,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = col < H
    base = row * H + col
    fg_base = row * (2 * H) + col
    h = tl.load(h_ptr + base, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + base, mask=mask, other=0.0).to(tl.float32)
    f = _libdevice_tanh(tl.load(fg_ptr + fg_base, mask=mask, other=0.0).to(tl.float32))
    g = _libdevice_tanh(tl.load(fg_ptr + fg_base + H, mask=mask, other=0.0).to(tl.float32))
    do = tl.load(do_ptr + base, mask=mask, other=0.0).to(tl.float32)
    tl.store(dh_ptr + base, do * (1.0 - f), mask=mask)
    tl.store(dm_ptr + base, do * g, mask=mask)
    tl.store(dfg_ptr + fg_base, -do * h * (1.0 - f * f), mask=mask)
    tl.store(dfg_ptr + fg_base + H, do * m * (1.0 - g * g), mask=mask)


class _FusedMessageGateBlendPacked(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h: torch.Tensor, m: torch.Tensor, fg_logits: torch.Tensor) -> torch.Tensor:
        lead = h.shape[:-1]
        H = h.shape[-1]
        hc = h.contiguous().view(-1, H)
        mc = m.contiguous().view(-1, H)
        fgc = fg_logits.contiguous().view(-1, 2 * H)
        n_rows = hc.shape[0]
        out = torch.empty((n_rows, H), device=hc.device, dtype=torch.float32)
        if n_rows > 0:
            block_h = 256 if (H % 256 == 0) else 128
            _message_gate_blend_packed_fwd_kernel[(n_rows, triton.cdiv(H, block_h))](
                hc, mc, fgc, out, n_rows, H=H, BLOCK_H=block_h, num_warps=4
            )
        ctx.save_for_backward(hc, mc, fgc)
        ctx.meta = (lead, H)
        return out.view(*lead, H)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        hc, mc, fgc = ctx.saved_tensors
        lead, H = ctx.meta
        n_rows = hc.shape[0]
        doc = grad_out.contiguous().view(n_rows, H)
        dh = torch.empty_like(hc)
        dm = torch.empty_like(mc)
        dfg = torch.empty_like(fgc)
        if n_rows > 0:
            block_h = 256 if (H % 256 == 0) else 128
            _message_gate_blend_packed_bwd_kernel[(n_rows, triton.cdiv(H, block_h))](
                hc, mc, fgc, doc, dh, dm, dfg, n_rows, H=H, BLOCK_H=block_h, num_warps=4
            )
        return dh.view(*lead, H), dm.view(*lead, H), dfg.view(*lead, 2 * H)


def fused_message_gate_blend_packed(h: torch.Tensor, m: torch.Tensor, fg_logits: torch.Tensor) -> torch.Tensor:
    return _FusedMessageGateBlendPacked.apply(h, m, fg_logits)


# =============================================================================
# 6. Fused FlexAttention Sink-Scale + Transpose (OPT-06)
# =============================================================================


@triton.jit(do_not_specialize=["seq_len"])
def _sink_scale_transpose_fwd_kernel(
    out_ptr,    # [B, H, Q, D]
    lse_ptr,    # [B, H, Q]
    sinks_ptr,  # [B, H, Q, 1]
    y_ptr,      # [B, Q, H, D]
    seq_len,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    bq = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    b = bq // seq_len
    q = bq % seq_len
    d = tl.arange(0, BLOCK_D)
    d_mask = d < D

    lse_idx = (b * H + h) * seq_len + q
    lse_v = tl.load(lse_ptr + lse_idx).to(tl.float32)
    sink_v = tl.load(sinks_ptr + lse_idx).to(tl.float32)
    diff = lse_v - sink_v
    share = tl.where(diff < -80.0, 0.0, tl.sigmoid(diff))

    o_v = tl.load(out_ptr + lse_idx * D + d, mask=d_mask, other=0.0).to(tl.float32)
    tl.store(y_ptr + (bq * H + h) * D + d, o_v * share, mask=d_mask)


@triton.jit(do_not_specialize=["seq_len"])
def _sink_scale_transpose_bwd_kernel(
    out_ptr,     # [B, H, Q, D]
    lse_ptr,     # [B, H, Q]
    sinks_ptr,   # [B, H, Q, 1]
    dy_ptr,      # [B, Q, H, D]
    do_ptr,      # [B, H, Q, D]
    dlse_ptr,    # [B, H, Q]
    dsinks_ptr,  # [B, H, Q, 1]
    seq_len,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    NEED_DSINKS: tl.constexpr,
):
    bq = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    b = bq // seq_len
    q = bq % seq_len
    d = tl.arange(0, BLOCK_D)
    d_mask = d < D

    lse_idx = (b * H + h) * seq_len + q
    lse_v = tl.load(lse_ptr + lse_idx).to(tl.float32)
    sink_v = tl.load(sinks_ptr + lse_idx).to(tl.float32)
    diff = lse_v - sink_v
    share = tl.where(diff < -80.0, 0.0, tl.sigmoid(diff))

    o_v = tl.load(out_ptr + lse_idx * D + d, mask=d_mask, other=0.0).to(tl.float32)
    dy_v = tl.load(dy_ptr + (bq * H + h) * D + d, mask=d_mask, other=0.0).to(tl.float32)
    tl.store(do_ptr + lse_idx * D + d, dy_v * share, mask=d_mask)

    dot = tl.sum(dy_v * o_v, axis=0)
    d_logit = dot * share * (1.0 - share)
    tl.store(dlse_ptr + lse_idx, d_logit)
    if NEED_DSINKS:
        tl.store(dsinks_ptr + lse_idx, -d_logit)


class _FusedSinkScaleTranspose(torch.autograd.Function):
    @staticmethod
    def forward(ctx, out: torch.Tensor, lse: torch.Tensor, sinks: torch.Tensor) -> torch.Tensor:
        B, H, Q, D = out.shape
        out_c = out.contiguous()
        lse_c = lse.contiguous()
        sinks_c = sinks.contiguous()
        y = torch.empty((B, Q, H, D), device=out_c.device, dtype=out_c.dtype)
        block_d = triton.next_power_of_2(D)
        if B * Q > 0:
            _sink_scale_transpose_fwd_kernel[(B * Q, H)](
                out_c, lse_c, sinks_c, y, Q, H=H, D=D, BLOCK_D=block_d, num_warps=4
            )
        ctx.save_for_backward(out_c, lse_c, sinks_c)
        return y

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        out_c, lse_c, sinks_c = ctx.saved_tensors
        B, H, Q, D = out_c.shape
        dy_c = grad_y.contiguous()
        do = torch.empty_like(out_c)
        dlse = torch.empty_like(lse_c)
        need_dsinks = ctx.needs_input_grad[2]
        dsinks = torch.empty_like(sinks_c) if need_dsinks else lse_c
        block_d = triton.next_power_of_2(D)
        if B * Q > 0:
            _sink_scale_transpose_bwd_kernel[(B * Q, H)](
                out_c,
                lse_c,
                sinks_c,
                dy_c,
                do,
                dlse,
                dsinks,
                Q,
                H=H,
                D=D,
                BLOCK_D=block_d,
                NEED_DSINKS=need_dsinks,
                num_warps=4,
            )
        return do, dlse, (dsinks if need_dsinks else None)


def fused_sink_scale_transpose(out: torch.Tensor, lse: torch.Tensor, sinks: torch.Tensor) -> torch.Tensor:
    """Fused ``(out.float() * sigmoid(lse - sinks)).to(out.dtype).transpose(1, 2).contiguous()``."""
    return _FusedSinkScaleTranspose.apply(out, lse, sinks)


# =============================================================================
# 7. Zero-Unfold Dynamic Short Convolution (OPT-04, packed & unpacked)
# =============================================================================


@triton.jit(do_not_specialize=["seq_len"])
def _dyn_conv_fwd_kernel(
    x_ptr,       # [B, S, H]
    dyn_w_ptr,   # [B, S, NUM_HEADS, K]
    stat_w_ptr,  # [K, H]
    pos_ptr,     # [S] (unused when HAS_POS=False)
    out_ptr,     # [B, S, H]
    seq_len,
    H: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    K: tl.constexpr,
    INV_SCALE: tl.constexpr,
    HAS_POS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    b_s = tl.program_id(0).to(tl.int64)
    b = b_s // seq_len
    s = b_s % seq_len
    hs = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = hs < H
    head_idx = hs // HEAD_DIM

    pos_s = tl.load(pos_ptr + s) if HAS_POS else s
    res = tl.load(x_ptr + (b * seq_len + s) * H + hs, mask=h_mask, other=0.0).to(tl.float32)
    acc = res

    for lag in tl.static_range(K):
        valid = (s >= lag) & (pos_s >= lag) if HAS_POS else (s >= lag)
        if valid:
            x_lag = tl.load(x_ptr + (b * seq_len + (s - lag)) * H + hs, mask=h_mask, other=0.0).to(tl.float32)
            w_stat = tl.load(stat_w_ptr + lag * H + hs, mask=h_mask, other=0.0).to(tl.float32)
            w_dyn = tl.load(
                dyn_w_ptr + ((b * seq_len + s) * NUM_HEADS + head_idx) * K + lag, mask=h_mask, other=0.0
            ).to(tl.float32)
            acc += x_lag * (w_stat + w_dyn)

    tl.store(out_ptr + (b * seq_len + s) * H + hs, acc * INV_SCALE, mask=h_mask)


@triton.jit(do_not_specialize=["seq_len"])
def _dyn_conv_bwd_dx_ddyn_kernel(
    x_ptr,       # [B, S, H]
    dyn_w_ptr,   # [B, S, NUM_HEADS, K]
    stat_w_ptr,  # [K, H]
    pos_ptr,     # [S]
    dout_ptr,    # [B, S, H]
    dx_ptr,      # [B, S, H]
    ddyn_w_ptr,  # [B, S, NUM_HEADS, K]
    seq_len,
    H: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    K: tl.constexpr,
    INV_SCALE: tl.constexpr,
    HAS_POS: tl.constexpr,
    NEED_DDYN: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Fast backward when static_weight is frozen (LoRA SFT): 1 CTA per (token, head), zero atomics, zero loop."""
    b_s = tl.program_id(0).to(tl.int64)
    head_id = tl.program_id(1).to(tl.int64)
    b = b_s // seq_len
    s = b_s % seq_len
    d = tl.arange(0, BLOCK_H)
    h_mask = d < HEAD_DIM
    hs = head_id * HEAD_DIM + d

    pos_s = tl.load(pos_ptr + s) if HAS_POS else s
    do_s = tl.load(dout_ptr + (b * seq_len + s) * H + hs, mask=h_mask, other=0.0).to(tl.float32) * INV_SCALE

    if NEED_DDYN:
        for lag in tl.static_range(K):
            valid_past = (s >= lag) & (pos_s >= lag) if HAS_POS else (s >= lag)
            if valid_past:
                x_past = tl.load(x_ptr + (b * seq_len + (s - lag)) * H + hs, mask=h_mask, other=0.0).to(tl.float32)
                val = tl.sum(do_s * x_past, axis=0)
            else:
                val = 0.0
            tl.store(ddyn_w_ptr + ((b * seq_len + s) * NUM_HEADS + head_id) * K + lag, val)

    dx_acc = do_s
    for lag in tl.static_range(K):
        t = s + lag
        if t < seq_len:
            pos_t = tl.load(pos_ptr + t) if HAS_POS else t
            if pos_t >= lag:
                do_t = tl.load(dout_ptr + (b * seq_len + t) * H + hs, mask=h_mask, other=0.0).to(tl.float32) * INV_SCALE
                w_stat = tl.load(stat_w_ptr + lag * H + hs, mask=h_mask, other=0.0).to(tl.float32)
                w_dyn = tl.load(dyn_w_ptr + ((b * seq_len + t) * NUM_HEADS + head_id) * K + lag).to(tl.float32)
                dx_acc += do_t * (w_stat + w_dyn)

    tl.store(dx_ptr + (b * seq_len + s) * H + hs, dx_acc, mask=h_mask)


@triton.jit(do_not_specialize=["batch_size", "seq_len"])
def _dyn_conv_bwd_full_kernel(
    x_ptr,           # [B, S, H]
    dyn_w_ptr,       # [B, S, NUM_HEADS, K]
    stat_w_ptr,      # [K, H]
    pos_ptr,         # [S]
    dout_ptr,        # [B, S, H]
    dx_ptr,          # [B, S, H]
    ddyn_w_ptr,      # [B, S, NUM_HEADS, K]
    dstat_part_ptr,  # [N_GROUPS, K, H] (fp32 partial -> reduced cleanly, zero atomics)
    batch_size,
    seq_len,
    H: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    K: tl.constexpr,
    INV_SCALE: tl.constexpr,
    HAS_POS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    g_id = tl.program_id(0).to(tl.int64)
    n_groups = tl.num_programs(0).to(tl.int64)
    head_id = tl.program_id(1).to(tl.int64)
    d = tl.arange(0, BLOCK_H)
    h_mask = d < HEAD_DIM
    hs = head_id * HEAD_DIM + d

    total = batch_size * seq_len
    ds0 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    ds1 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    ds2 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    ds3 = tl.zeros((BLOCK_H,), dtype=tl.float32)

    idx = g_id
    while idx < total:
        b = idx // seq_len
        s = idx % seq_len
        pos_s = tl.load(pos_ptr + s) if HAS_POS else s
        do_s = tl.load(dout_ptr + (b * seq_len + s) * H + hs, mask=h_mask, other=0.0).to(tl.float32) * INV_SCALE

        for lag in tl.static_range(K):
            valid_past = (s >= lag) & (pos_s >= lag) if HAS_POS else (s >= lag)
            if valid_past:
                x_past = tl.load(x_ptr + (b * seq_len + (s - lag)) * H + hs, mask=h_mask, other=0.0).to(tl.float32)
                prod = do_s * x_past
                tl.store(ddyn_w_ptr + ((b * seq_len + s) * NUM_HEADS + head_id) * K + lag, tl.sum(prod, axis=0))
                if lag == 0:
                    ds0 += prod
                elif lag == 1:
                    ds1 += prod
                elif lag == 2:
                    ds2 += prod
                elif lag == 3:
                    ds3 += prod
            else:
                tl.store(ddyn_w_ptr + ((b * seq_len + s) * NUM_HEADS + head_id) * K + lag, 0.0)

        dx_acc = do_s
        for lag in tl.static_range(K):
            t = s + lag
            if t < seq_len:
                pos_t = tl.load(pos_ptr + t) if HAS_POS else t
                if pos_t >= lag:
                    do_t = (
                        tl.load(dout_ptr + (b * seq_len + t) * H + hs, mask=h_mask, other=0.0).to(tl.float32)
                        * INV_SCALE
                    )
                    w_stat = tl.load(stat_w_ptr + lag * H + hs, mask=h_mask, other=0.0).to(tl.float32)
                    w_dyn = tl.load(dyn_w_ptr + ((b * seq_len + t) * NUM_HEADS + head_id) * K + lag).to(tl.float32)
                    dx_acc += do_t * (w_stat + w_dyn)

        tl.store(dx_ptr + (b * seq_len + s) * H + hs, dx_acc, mask=h_mask)
        idx += n_groups

    if K > 0:
        tl.store(dstat_part_ptr + (g_id * K + 0) * H + hs, ds0, mask=h_mask)
    if K > 1:
        tl.store(dstat_part_ptr + (g_id * K + 1) * H + hs, ds1, mask=h_mask)
    if K > 2:
        tl.store(dstat_part_ptr + (g_id * K + 2) * H + hs, ds2, mask=h_mask)
    if K > 3:
        tl.store(dstat_part_ptr + (g_id * K + 3) * H + hs, ds3, mask=h_mask)


class _FusedDynamicShortConv(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        dynamic_weights: torch.Tensor,
        static_weight: torch.Tensor,
        positions: torch.Tensor | None,
        num_heads: int,
        kernel_size: int,
    ) -> torch.Tensor:
        B, S, H = hidden_states.shape
        head_dim = H // num_heads
        x_c = hidden_states.contiguous()
        dw_c = dynamic_weights.contiguous().view(B, S, num_heads, kernel_size)
        sw_c = static_weight.contiguous()
        has_pos = positions is not None
        pos_c = positions.contiguous() if has_pos else x_c
        out = torch.empty_like(x_c)
        inv_scale = 1.0 / math.sqrt(2 * kernel_size + 1)

        if B * S > 0:
            block_h = 256 if (H % 256 == 0) else 128
            _dyn_conv_fwd_kernel[(B * S, triton.cdiv(H, block_h))](
                x_c,
                dw_c,
                sw_c,
                pos_c,
                out,
                S,
                H=H,
                HEAD_DIM=head_dim,
                NUM_HEADS=num_heads,
                K=kernel_size,
                INV_SCALE=inv_scale,
                HAS_POS=has_pos,
                BLOCK_H=block_h,
                num_warps=4,
            )
        ctx.save_for_backward(x_c, dw_c, sw_c, positions.contiguous() if has_pos else None)
        ctx.meta = (B, S, H, num_heads, head_dim, kernel_size, inv_scale, dynamic_weights.shape, has_pos)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_c, dw_c, sw_c, pos_c = ctx.saved_tensors
        B, S, H, num_heads, head_dim, K, inv_scale, dw_shape, has_pos = ctx.meta
        dout_c = grad_out.contiguous()
        dx = torch.empty_like(x_c)
        need_ddyn = ctx.needs_input_grad[1]
        need_dstat = ctx.needs_input_grad[2]
        ddyn_w = torch.empty_like(dw_c) if (need_ddyn or need_dstat) else x_c
        block_h = triton.next_power_of_2(head_dim)
        pos_arg = pos_c if has_pos else x_c

        if not need_dstat:
            if B * S > 0:
                _dyn_conv_bwd_dx_ddyn_kernel[(B * S, num_heads)](
                    x_c,
                    dw_c,
                    sw_c,
                    pos_arg,
                    dout_c,
                    dx,
                    ddyn_w,
                    S,
                    H=H,
                    HEAD_DIM=head_dim,
                    NUM_HEADS=num_heads,
                    K=K,
                    INV_SCALE=inv_scale,
                    HAS_POS=has_pos,
                    NEED_DDYN=need_ddyn,
                    BLOCK_H=block_h,
                    num_warps=4,
                )
            return dx, (ddyn_w.view(dw_shape) if need_ddyn else None), None, None, None, None

        n_groups = min(max(B * S, 1), 128)
        dstat_part = torch.zeros((n_groups, K, H), device=x_c.device, dtype=torch.float32)
        if B * S > 0:
            _dyn_conv_bwd_full_kernel[(n_groups, num_heads)](
                x_c,
                dw_c,
                sw_c,
                pos_arg,
                dout_c,
                dx,
                ddyn_w,
                dstat_part,
                B,
                S,
                H=H,
                HEAD_DIM=head_dim,
                NUM_HEADS=num_heads,
                K=K,
                INV_SCALE=inv_scale,
                HAS_POS=has_pos,
                BLOCK_H=block_h,
                num_warps=4,
            )
        dstat = dstat_part.sum(dim=0).to(sw_c.dtype)
        return dx, (ddyn_w.view(dw_shape) if need_ddyn else None), dstat, None, None, None


def fused_dynamic_short_conv(
    hidden_states: torch.Tensor,
    dynamic_weights: torch.Tensor,
    static_weight: torch.Tensor,
    *,
    num_heads: int,
    kernel_size: int,
    positions: torch.Tensor | None = None,
) -> torch.Tensor:
    """Zero-unfold fused Triton ``DynamicShortConvolution`` for packed or unpacked sequences."""
    return _FusedDynamicShortConv.apply(hidden_states, dynamic_weights, static_weight, positions, num_heads, kernel_size)


# =============================================================================
# 8. Zero-Transpose Static Short Convolution (OPT-07, packed & unpacked)
# =============================================================================


@triton.jit(do_not_specialize=["seq_len"])
def _short_conv_fwd_kernel(
    x_ptr,      # [B, S, H]
    w_ptr,      # [K, H] (already flipped so lag=0 is current token)
    bias_ptr,   # [H] (unused when HAS_BIAS=False)
    pos_ptr,    # [S] (unused when HAS_POS=False)
    out_ptr,    # [B, S, H]
    seq_len,
    H: tl.constexpr,
    K: tl.constexpr,
    INV_SCALE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_POS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    b_s = tl.program_id(0).to(tl.int64)
    b = b_s // seq_len
    s = b_s % seq_len
    hs = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = hs < H

    pos_s = tl.load(pos_ptr + s) if HAS_POS else s
    acc = tl.load(x_ptr + (b * seq_len + s) * H + hs, mask=h_mask, other=0.0).to(tl.float32)
    if HAS_BIAS:
        acc += tl.load(bias_ptr + hs, mask=h_mask, other=0.0).to(tl.float32)

    for lag in tl.static_range(K):
        valid = (s >= lag) & (pos_s >= lag) if HAS_POS else (s >= lag)
        if valid:
            x_lag = tl.load(x_ptr + (b * seq_len + (s - lag)) * H + hs, mask=h_mask, other=0.0).to(tl.float32)
            w_lag = tl.load(w_ptr + lag * H + hs, mask=h_mask, other=0.0).to(tl.float32)
            acc += x_lag * w_lag

    tl.store(out_ptr + (b * seq_len + s) * H + hs, acc * INV_SCALE, mask=h_mask)


@triton.jit(do_not_specialize=["seq_len"])
def _short_conv_bwd_dx_kernel(
    w_ptr,     # [K, H]
    pos_ptr,   # [S]
    dout_ptr,  # [B, S, H]
    dx_ptr,    # [B, S, H]
    seq_len,
    H: tl.constexpr,
    K: tl.constexpr,
    INV_SCALE: tl.constexpr,
    HAS_POS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    b_s = tl.program_id(0).to(tl.int64)
    b = b_s // seq_len
    s = b_s % seq_len
    hs = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = hs < H

    dx_acc = tl.load(dout_ptr + (b * seq_len + s) * H + hs, mask=h_mask, other=0.0).to(tl.float32) * INV_SCALE
    for lag in tl.static_range(K):
        t = s + lag
        if t < seq_len:
            pos_t = tl.load(pos_ptr + t) if HAS_POS else t
            if pos_t >= lag:
                do_t = tl.load(dout_ptr + (b * seq_len + t) * H + hs, mask=h_mask, other=0.0).to(tl.float32) * INV_SCALE
                w_lag = tl.load(w_ptr + lag * H + hs, mask=h_mask, other=0.0).to(tl.float32)
                dx_acc += do_t * w_lag

    tl.store(dx_ptr + (b * seq_len + s) * H + hs, dx_acc, mask=h_mask)


@triton.jit(do_not_specialize=["batch_size", "seq_len"])
def _short_conv_bwd_dw_db_kernel(
    x_ptr,        # [B, S, H]
    pos_ptr,      # [S]
    dout_ptr,     # [B, S, H]
    dw_part_ptr,  # [N_GROUPS, K, H]
    db_part_ptr,  # [N_GROUPS, H]
    batch_size,
    seq_len,
    H: tl.constexpr,
    K: tl.constexpr,
    INV_SCALE: tl.constexpr,
    HAS_POS: tl.constexpr,
    NEED_DB: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    g_id = tl.program_id(0).to(tl.int64)
    n_groups = tl.num_programs(0).to(tl.int64)
    hs = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = hs < H
    total = batch_size * seq_len

    dw0 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    dw1 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    dw2 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    dw3 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    db = tl.zeros((BLOCK_H,), dtype=tl.float32)

    idx = g_id
    while idx < total:
        b = idx // seq_len
        s = idx % seq_len
        pos_s = tl.load(pos_ptr + s) if HAS_POS else s
        do_s = tl.load(dout_ptr + (b * seq_len + s) * H + hs, mask=h_mask, other=0.0).to(tl.float32) * INV_SCALE
        if NEED_DB:
            db += do_s
        for lag in tl.static_range(K):
            valid_past = (s >= lag) & (pos_s >= lag) if HAS_POS else (s >= lag)
            if valid_past:
                x_past = tl.load(x_ptr + (b * seq_len + (s - lag)) * H + hs, mask=h_mask, other=0.0).to(tl.float32)
                prod = do_s * x_past
                if lag == 0:
                    dw0 += prod
                elif lag == 1:
                    dw1 += prod
                elif lag == 2:
                    dw2 += prod
                elif lag == 3:
                    dw3 += prod
        idx += n_groups

    if K > 0:
        tl.store(dw_part_ptr + (g_id * K + 0) * H + hs, dw0, mask=h_mask)
    if K > 1:
        tl.store(dw_part_ptr + (g_id * K + 1) * H + hs, dw1, mask=h_mask)
    if K > 2:
        tl.store(dw_part_ptr + (g_id * K + 2) * H + hs, dw2, mask=h_mask)
    if K > 3:
        tl.store(dw_part_ptr + (g_id * K + 3) * H + hs, dw3, mask=h_mask)
    if NEED_DB:
        tl.store(db_part_ptr + g_id * H + hs, db, mask=h_mask)


class _FusedShortConv(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        positions: torch.Tensor | None,
        kernel_size: int,
        w_flip_cached: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, S, H = hidden_states.shape
        x_c = hidden_states.contiguous()
        # Conv1d weight is [H, 1, K] with weight[:, 0, K - 1 - lag] multiplying x[t - lag].
        if w_flip_cached is not None:
            w_flip = w_flip_cached
        else:
            w_flip = weight.reshape(H, kernel_size).float().t().flip(0).contiguous()
        has_bias = bias is not None
        bias_c = bias.contiguous() if has_bias else x_c
        has_pos = positions is not None
        pos_c = positions.contiguous() if has_pos else x_c
        out = torch.empty_like(x_c)
        inv_scale = 1.0 / math.sqrt(kernel_size + 1)

        if B * S > 0:
            block_h = 256 if (H % 256 == 0) else 128
            _short_conv_fwd_kernel[(B * S, triton.cdiv(H, block_h))](
                x_c,
                w_flip,
                bias_c,
                pos_c,
                out,
                S,
                H=H,
                K=kernel_size,
                INV_SCALE=inv_scale,
                HAS_BIAS=has_bias,
                HAS_POS=has_pos,
                BLOCK_H=block_h,
                num_warps=4,
            )
        ctx.save_for_backward(
            x_c if (weight.requires_grad or (bias is not None and bias.requires_grad)) else None,
            w_flip,
            positions.contiguous() if has_pos else None,
        )
        ctx.meta = (
            B,
            S,
            H,
            kernel_size,
            inv_scale,
            has_bias,
            has_pos,
            weight.shape,
            weight.dtype,
            bias.dtype if has_bias else None,
        )
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_c, w_flip, pos_c = ctx.saved_tensors
        B, S, H, K, inv_scale, has_bias, has_pos, w_shape, w_dtype, b_dtype = ctx.meta
        dout_c = grad_out.contiguous()
        need_dx = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]
        need_db = has_bias and ctx.needs_input_grad[2]
        pos_arg = pos_c if has_pos else dout_c
        block_h = 256 if (H % 256 == 0) else 128

        dx = None
        if need_dx:
            dx = torch.empty_like(dout_c)
            if B * S > 0:
                _short_conv_bwd_dx_kernel[(B * S, triton.cdiv(H, block_h))](
                    w_flip,
                    pos_arg,
                    dout_c,
                    dx,
                    S,
                    H=H,
                    K=K,
                    INV_SCALE=inv_scale,
                    HAS_POS=has_pos,
                    BLOCK_H=block_h,
                    num_warps=4,
                )

        dw = None
        db = None
        if need_dw or need_db:
            n_groups = min(max(B * S, 1), 128)
            dw_part = torch.zeros((n_groups, K, H), device=dout_c.device, dtype=torch.float32)
            db_part = (
                torch.zeros((n_groups, H), device=dout_c.device, dtype=torch.float32) if need_db else dw_part
            )
            if B * S > 0:
                _short_conv_bwd_dw_db_kernel[(n_groups, triton.cdiv(H, block_h))](
                    x_c,
                    pos_arg,
                    dout_c,
                    dw_part,
                    db_part,
                    B,
                    S,
                    H=H,
                    K=K,
                    INV_SCALE=inv_scale,
                    HAS_POS=has_pos,
                    NEED_DB=need_db,
                    BLOCK_H=block_h,
                    num_warps=4,
                )
            if need_dw:
                dw = dw_part.sum(dim=0).flip(0).t().contiguous().view(w_shape).to(w_dtype)
            if need_db:
                db = db_part.sum(dim=0).to(b_dtype)

        return dx, dw, db, None, None, None


def fused_short_conv(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    kernel_size: int,
    positions: torch.Tensor | None = None,
    w_flip_cached: torch.Tensor | None = None,
) -> torch.Tensor:
    """Zero-transpose fused Triton ``ShortConvolution`` for packed or unpacked sequences."""
    return _FusedShortConv.apply(hidden_states, weight, bias, positions, kernel_size, w_flip_cached)


# =============================================================================
# 9. Zero-Atomic MoE Permute-Gather & Weighted Unpermute-Combine (OPT-11)
# =============================================================================


@triton.jit(do_not_specialize=["n_slots"])
def _moe_permute_fwd_kernel(
    x_ptr,     # [T, H]
    perm_ptr,  # [T*K] int32: sorted slot s -> flat idx (t * K + k)
    out_ptr,   # [T*K, H]
    n_slots,
    H: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    s = tl.program_id(0).to(tl.int64)
    hs = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = hs < H
    t = tl.load(perm_ptr + s).to(tl.int64) // TOP_K
    v = tl.load(x_ptr + t * H + hs, mask=mask, other=0.0)
    tl.store(out_ptr + s * H + hs, v, mask=mask)


@triton.jit(do_not_specialize=["n_tokens"])
def _moe_permute_bwd_kernel(
    dperm_ptr,     # [T*K, H]
    inv_perm_ptr,  # [T, K] int32: (t, k) -> sorted slot s
    dx_ptr,        # [T, H]
    n_tokens,
    H: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Gather-style backward: sums each token's TOP_K expert gradients with ZERO atomic adds."""
    t = tl.program_id(0).to(tl.int64)
    hs = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = hs < H
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        s = tl.load(inv_perm_ptr + t * TOP_K + k).to(tl.int64)
        acc += tl.load(dperm_ptr + s * H + hs, mask=mask, other=0.0).to(tl.float32)
    tl.store(dx_ptr + t * H + hs, acc, mask=mask)


class _FusedMoEPermute(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, hidden_states: torch.Tensor, perm32: torch.Tensor, inv_perm32: torch.Tensor, top_k: int
    ) -> torch.Tensor:
        T, H = hidden_states.shape
        n_slots = T * top_k
        x_c = hidden_states.contiguous()
        out = torch.empty((n_slots, H), device=x_c.device, dtype=x_c.dtype)
        if n_slots > 0:
            block_h = 256 if (H % 256 == 0) else 128
            _moe_permute_fwd_kernel[(n_slots, triton.cdiv(H, block_h))](
                x_c, perm32, out, n_slots, H=H, TOP_K=top_k, BLOCK_H=block_h, num_warps=4
            )
        ctx.save_for_backward(inv_perm32)
        ctx.meta = (T, H, top_k)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (inv_perm32,) = ctx.saved_tensors
        T, H, top_k = ctx.meta
        do_c = grad_out.contiguous()
        dx = torch.empty((T, H), device=do_c.device, dtype=do_c.dtype)
        if T > 0:
            block_h = 256 if (H % 256 == 0) else 128
            _moe_permute_bwd_kernel[(T, triton.cdiv(H, block_h))](
                do_c, inv_perm32, dx, T, H=H, TOP_K=top_k, BLOCK_H=block_h, num_warps=4
            )
        return dx, None, None, None


@triton.jit(do_not_specialize=["n_tokens"])
def _moe_combine_fwd_kernel(
    exp_ptr,       # [T*K, H]
    weights_ptr,   # [T, K]
    inv_perm_ptr,  # [T, K] int32
    out_ptr,       # [T, H]
    n_tokens,
    H: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Exact FP32 weighted gather-sum over TOP_K experts per token: zero atomics, zero FP32 temp buffer."""
    t = tl.program_id(0).to(tl.int64)
    hs = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = hs < H
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        s = tl.load(inv_perm_ptr + t * TOP_K + k).to(tl.int64)
        w = tl.load(weights_ptr + t * TOP_K + k).to(tl.float32)
        v = tl.load(exp_ptr + s * H + hs, mask=mask, other=0.0).to(tl.float32)
        acc += w * v
    tl.store(out_ptr + t * H + hs, acc, mask=mask)


@triton.jit(do_not_specialize=["n_slots"])
def _moe_combine_bwd_kernel(
    exp_ptr,       # [T*K, H]
    weights_ptr,   # [T, K]
    inv_perm_ptr,  # [T, K] int32
    dout_ptr,      # [T, H]
    dexp_ptr,      # [T*K, H]
    dw_ptr,        # [T, K]
    n_slots,
    H: tl.constexpr,
    TOP_K: tl.constexpr,
    NEED_DW: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Single-pass backward for (t, k): writes d_expert_out[s, :] and reduces d_weights[t, k] with zero atomics."""
    tk = tl.program_id(0).to(tl.int64)
    t = tk // TOP_K
    s = tl.load(inv_perm_ptr + tk).to(tl.int64)
    w = tl.load(weights_ptr + tk).to(tl.float32)
    dot = 0.0
    for h_start in tl.static_range(0, H, BLOCK_H):
        hs = h_start + tl.arange(0, BLOCK_H)
        mask = hs < H
        dy = tl.load(dout_ptr + t * H + hs, mask=mask, other=0.0).to(tl.float32)
        tl.store(dexp_ptr + s * H + hs, dy * w, mask=mask)
        if NEED_DW:
            v = tl.load(exp_ptr + s * H + hs, mask=mask, other=0.0).to(tl.float32)
            dot += tl.sum(dy * v, axis=0)
    if NEED_DW:
        tl.store(dw_ptr + tk, dot)


class _FusedMoEUnpermuteCombine(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        expert_out: torch.Tensor,
        top_k_weights: torch.Tensor,
        inv_perm32: torch.Tensor,
        top_k: int,
    ) -> torch.Tensor:
        T = top_k_weights.shape[0]
        H = expert_out.shape[1]
        exp_c = expert_out.contiguous()
        w_c = top_k_weights.contiguous()
        out = torch.empty((T, H), device=exp_c.device, dtype=exp_c.dtype)
        if T > 0:
            block_h = 256 if (H % 256 == 0) else 128
            _moe_combine_fwd_kernel[(T, triton.cdiv(H, block_h))](
                exp_c, w_c, inv_perm32, out, T, H=H, TOP_K=top_k, BLOCK_H=block_h, num_warps=4
            )
        ctx.save_for_backward(exp_c, w_c, inv_perm32)
        ctx.meta = (T, H, top_k)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        exp_c, w_c, inv_perm32 = ctx.saved_tensors
        T, H, top_k = ctx.meta
        n_slots = T * top_k
        do_c = grad_out.contiguous()
        dexp = torch.empty_like(exp_c)
        need_dw = ctx.needs_input_grad[1]
        dw = torch.empty_like(w_c) if need_dw else w_c
        if n_slots > 0:
            block_h = 512 if H >= 512 else triton.next_power_of_2(H)
            _moe_combine_bwd_kernel[(n_slots,)](
                exp_c,
                w_c,
                inv_perm32,
                do_c,
                dexp,
                dw,
                n_slots,
                H=H,
                TOP_K=top_k,
                NEED_DW=need_dw,
                BLOCK_H=block_h,
                num_warps=4,
            )
        return dexp, (dw if need_dw else None), None, None


def fused_moe_permute(
    hidden_states: torch.Tensor, perm32: torch.Tensor, inv_perm32: torch.Tensor, top_k: int
) -> torch.Tensor:
    return _FusedMoEPermute.apply(hidden_states, perm32, inv_perm32, top_k)


def fused_moe_unpermute_combine(
    expert_out: torch.Tensor, top_k_weights: torch.Tensor, inv_perm32: torch.Tensor, top_k: int
) -> torch.Tensor:
    return _FusedMoEUnpermuteCombine.apply(expert_out, top_k_weights, inv_perm32, top_k)


# ---------------------------------------------------------------------------
# OPT-26: Fused Sigmoid Gate Multiply (Inkling2*GatedOutputProjection)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_elem"])
def _sigmoid_gate_mul_fwd_kernel(a_ptr, g_ptr, out_ptr, n_elem, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elem
    a = tl.load(a_ptr + offs, mask=mask, other=0.0)
    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    out = a.to(tl.float32) * tl.sigmoid(g)
    tl.store(out_ptr + offs, out.to(a.dtype), mask=mask)


@triton.jit(do_not_specialize=["n_elem"])
def _sigmoid_gate_mul_bwd_kernel(
    a_ptr,
    g_ptr,
    do_ptr,
    da_ptr,
    dg_ptr,
    n_elem,
    NEED_DA: tl.constexpr,
    NEED_DG: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elem
    do = tl.load(do_ptr + offs, mask=mask, other=0.0)
    g_raw = tl.load(g_ptr + offs, mask=mask, other=0.0)
    sig = tl.sigmoid(g_raw.to(tl.float32))
    do_f = do.to(tl.float32)
    if NEED_DA:
        tl.store(da_ptr + offs, (do_f * sig).to(do.dtype), mask=mask)
    if NEED_DG:
        a_f = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dg = do_f * a_f * sig * (1.0 - sig)
        tl.store(dg_ptr + offs, dg.to(g_raw.dtype), mask=mask)


class _FusedSigmoidGateMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attn_out: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
        a = attn_out.contiguous()
        g = gate_logits.contiguous()
        out = torch.empty_like(a)
        n = a.numel()
        if n > 0:
            _sigmoid_gate_mul_fwd_kernel[(triton.cdiv(n, 1024),)](a, g, out, n, BLOCK=1024, num_warps=4)
        ctx.save_for_backward(a, g)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        a, g = ctx.saved_tensors
        do = grad_out.contiguous()
        need_da, need_dg = ctx.needs_input_grad[:2]
        da = torch.empty_like(a) if need_da else a
        dg = torch.empty_like(g) if need_dg else g
        n = a.numel()
        if n > 0 and (need_da or need_dg):
            _sigmoid_gate_mul_bwd_kernel[(triton.cdiv(n, 1024),)](
                a, g, do, da, dg, n, NEED_DA=need_da, NEED_DG=need_dg, BLOCK=1024, num_warps=4
            )
        return (da if need_da else None), (dg if need_dg else None)


def fused_sigmoid_gate_mul(attn_out: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
    """Fused ``(attn_out.float() * torch.sigmoid(gate_logits.float())).to(attn_out.dtype)``."""
    return _FusedSigmoidGateMul.apply(attn_out, gate_logits)


# ---------------------------------------------------------------------------
# OPT-27: Fused L2Clip & ScaledL2Clip (Inkling2* Q/K/RPB head norms)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_rows"])
def _l2_clip_fwd_kernel(
    x_ptr,
    s_ptr,
    out_ptr,
    norm_ptr,
    n_rows,
    threshold,
    H: tl.constexpr,
    D: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    h = row % H
    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < D
    base = row * D + offs_d
    x = tl.load(x_ptr + base, mask=d_mask, other=0.0)
    u = x.to(tl.float32)
    if HAS_SCALE:
        s = tl.load(s_ptr + h * D + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        u = u * s
    r = tl.sqrt(tl.sum(u * u, axis=0))
    fac = tl.minimum(1.0, threshold / (r + 1e-6))
    tl.store(out_ptr + base, (u * fac).to(x.dtype), mask=d_mask)
    tl.store(norm_ptr + row, r)


@triton.jit(do_not_specialize=["n_rows"])
def _l2_clip_bwd_kernel(
    x_ptr,
    s_ptr,
    do_ptr,
    norm_ptr,
    dx_ptr,
    ds_ptr,
    n_rows,
    threshold,
    H: tl.constexpr,
    D: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    NEED_DS: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    h = row % H
    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < D
    base = row * D + offs_d
    x = tl.load(x_ptr + base, mask=d_mask, other=0.0)
    do = tl.load(do_ptr + base, mask=d_mask, other=0.0).to(tl.float32)
    r = tl.load(norm_ptr + row)
    x_f = x.to(tl.float32)
    if HAS_SCALE:
        s = tl.load(s_ptr + h * D + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        u = x_f * s
    else:
        s = 1.0
        u = x_f
    denom = r + 1e-6
    ratio = threshold / denom
    if ratio < 1.0:
        dot = tl.sum(do * u, axis=0)
        inv_r = tl.where(r > 0.0, 1.0 / r, 0.0)
        du = ratio * (do - (dot * inv_r / denom) * u)
    else:
        du = do
    dx = du * s if HAS_SCALE else du
    tl.store(dx_ptr + base, dx.to(x.dtype), mask=d_mask)
    if NEED_DS:
        tl.atomic_add(ds_ptr + h * D + offs_d, du * x_f, mask=d_mask)


class _FusedL2Clip(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: torch.Tensor | None, threshold: float) -> torch.Tensor:
        x_c = x.contiguous()
        orig_shape = x_c.shape
        D = orig_shape[-1]
        H = scale.shape[0] if scale is not None else 1
        n_rows = x_c.numel() // D
        out = torch.empty_like(x_c)
        norms = torch.empty((n_rows,), device=x_c.device, dtype=torch.float32)
        has_scale = scale is not None
        s_c = scale.contiguous() if has_scale else norms
        block_d = max(16, triton.next_power_of_2(D))
        if n_rows > 0:
            _l2_clip_fwd_kernel[(n_rows,)](
                x_c, s_c, out, norms, n_rows, float(threshold), H=H, D=D, HAS_SCALE=has_scale, BLOCK_D=block_d, num_warps=4
            )
        ctx.save_for_backward(x_c, s_c if has_scale else None, norms)
        ctx.meta = (n_rows, H, D, float(threshold), has_scale, block_d)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_c, s_c, norms = ctx.saved_tensors
        n_rows, H, D, threshold, has_scale, block_d = ctx.meta
        do_c = grad_out.contiguous()
        dx = torch.empty_like(x_c)
        need_ds = has_scale and ctx.needs_input_grad[1]
        ds = torch.zeros((H, D), device=x_c.device, dtype=torch.float32) if need_ds else norms
        if n_rows > 0:
            _l2_clip_bwd_kernel[(n_rows,)](
                x_c,
                s_c if has_scale else norms,
                do_c,
                norms,
                dx,
                ds,
                n_rows,
                threshold,
                H=H,
                D=D,
                HAS_SCALE=has_scale,
                NEED_DS=need_ds,
                BLOCK_D=block_d,
                num_warps=4,
            )
        return dx, (ds.to(s_c.dtype) if need_ds else None), None


def fused_l2_clip(hidden_states: torch.Tensor, scale: torch.Tensor | None, threshold: float) -> torch.Tensor:
    """Fused L2Clip / ScaledL2Clip keeping exact FP32 norm math with zero FP32 tensor copies."""
    return _FusedL2Clip.apply(hidden_states, scale, float(threshold))

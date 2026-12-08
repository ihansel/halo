"""Fused Triton kernels for Inkling 2 and Inkling-2-Mini (``inkling2`` & ``inkling2_loop``).

Eliminates eager FP32 materializations and kernel-launch overhead across:
  1. Softcapped SwiGLU (``Inkling2SoftcappedSwiGLU`` / ``Inkling2LoopSoftcappedSwiGLU``)
  2. Block & Message Attention Residuals (``Q in {1, 2, 3, 4}``, zero ``[T, K, H]`` HBM stack)
  3. Looped Cross-Pass MessageGate (fused dual unweighted RMSNorm+cat & dual-tanh blend)
  4. Striped BF16 Softcap + Vocab-Cut Fused Linear Cross-Entropy (active-token filtered, skips dW when frozen)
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

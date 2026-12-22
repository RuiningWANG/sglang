"""Gather four convolution taps per channel and advance independent decode slots."""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from sglang.srt.hardware_backend.npu.utils import is_npu_arch35


@triton.jit
def _pack_and_advance(X, State, Slots, Taps, C: tl.constexpr,
                      XS: tl.constexpr, XC: tl.constexpr, SS: tl.constexpr,
                      SC: tl.constexpr, ST: tl.constexpr, BLOCK: tl.constexpr,
                      JOIN_STORES: tl.constexpr = False):
    row = tl.program_id(0)
    ch = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    slot = tl.load(Slots + row).to(tl.int64)
    live = (ch < C) & (slot >= 0)
    state = State + tl.maximum(slot, 0) * SS + ch * SC
    h0 = tl.load(state, mask=live, other=0)
    h1 = tl.load(state + ST, mask=live, other=0)
    h2 = tl.load(state + 2 * ST, mask=live, other=0)
    x = tl.load(X + row * XS + ch * XC, mask=ch < C, other=0)
    if JOIN_STORES:
        # One contiguous store for [history0, history1, history2, input] per channel.
        values = tl.reshape(tl.join(tl.join(h0, h2), tl.join(h1, x)), (4 * BLOCK,))
        offset = tl.program_id(1) * (4 * BLOCK) + tl.arange(0, 4 * BLOCK)
        tl.store(Taps + row * C * 4 + offset, values, offset < C * 4)
    else:
        taps = Taps + (row * C + ch) * 4
        tl.store(taps, h0, ch < C)
        tl.store(taps + 1, h1, ch < C)
        tl.store(taps + 2, h2, ch < C)
        tl.store(taps + 3, x, ch < C)
    tl.store(state, h1, live)
    tl.store(state + ST, h2, live)
    tl.store(state + 2 * ST, x, live)


@triton.jit
def _gather_row(X, S, Slots, row, ch, XS: tl.constexpr, XC: tl.constexpr, SS: tl.constexpr, SC: tl.constexpr, ST: tl.constexpr):
    slot = tl.load(Slots + row).to(tl.int64)
    p = S + tl.maximum(slot, 0) * SS + ch * SC
    x = tl.load(X + row * XS + ch * XC)
    h0 = tl.load(p, mask=slot >= 0, other=0)
    h1 = tl.load(p + ST, mask=slot >= 0, other=0)
    h2 = tl.load(p + 2 * ST, mask=slot >= 0, other=0)
    tl.store(p, h1, slot >= 0)
    tl.store(p + ST, h2, slot >= 0)
    tl.store(p + 2 * ST, x, slot >= 0)
    return h0, h1, h2, x


@triton.jit
def _window_pack(X, State, Slots, Taps, N: tl.constexpr,
                 XS: tl.constexpr, XC: tl.constexpr, SS: tl.constexpr,
                 SC: tl.constexpr, ST: tl.constexpr, BLOCK: tl.constexpr):
    # Each program owns all slots of one channel tile. Active slot IDs are distinct.
    ch = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    a0, b0, c0, d0 = _gather_row(X, State, Slots, 0, ch, XS, XC, SS, SC, ST)
    a1, b1, c1, d1 = _gather_row(X, State, Slots, 1, ch, XS, XC, SS, SC, ST)
    if N >= 4:
        a2, b2, c2, d2 = _gather_row(X, State, Slots, 2, ch, XS, XC, SS, SC, ST)
        a3, b3, c3, d3 = _gather_row(X, State, Slots, 3, ch, XS, XC, SS, SC, ST)
    if N >= 8:
        a4, b4, c4, d4 = _gather_row(X, State, Slots, 4, ch, XS, XC, SS, SC, ST)
        a5, b5, c5, d5 = _gather_row(X, State, Slots, 5, ch, XS, XC, SS, SC, ST)
        a6, b6, c6, d6 = _gather_row(X, State, Slots, 6, ch, XS, XC, SS, SC, ST)
        a7, b7, c7, d7 = _gather_row(X, State, Slots, 7, ch, XS, XC, SS, SC, ST)
    if N == 2:
        a = tl.join(a0, a1)
        b = tl.join(b0, b1)
        c = tl.join(c0, c1)
        d = tl.join(d0, d1)
    elif N == 4:
        a = tl.join(tl.join(a0, a2), tl.join(a1, a3))
        b = tl.join(tl.join(b0, b2), tl.join(b1, b3))
        c = tl.join(tl.join(c0, c2), tl.join(c1, c3))
        d = tl.join(tl.join(d0, d2), tl.join(d1, d3))
    else:
        a = tl.join(tl.join(tl.join(a0, a4), tl.join(a2, a6)), tl.join(tl.join(a1, a5), tl.join(a3, a7)))
        b = tl.join(tl.join(tl.join(b0, b4), tl.join(b2, b6)), tl.join(tl.join(b1, b5), tl.join(b3, b7)))
        c = tl.join(tl.join(tl.join(c0, c4), tl.join(c2, c6)), tl.join(tl.join(c1, c5), tl.join(c3, c7)))
        d = tl.join(tl.join(tl.join(d0, d4), tl.join(d2, d6)), tl.join(tl.join(d1, d5), tl.join(d3, d7)))
    elems: tl.constexpr = BLOCK * N * 4
    full = tl.reshape(tl.join(tl.join(a, c), tl.join(b, d)), (elems,))
    tl.store(Taps + tl.program_id(0) * elems + tl.arange(0, elems), full)


def _conv_windows(x, weight, state, slots, block):
    n,c=x.shape
    assert n in (2,4,8) and c==24576 and c%block==0
    packed=x.new_empty(1,c,n*4)
    _window_pack[(c//block,)](x,state,slots.contiguous(),packed,n,*x.stride(),*state.stride(),block)
    conv=F.conv1d(packed,weight.unsqueeze(1),stride=4,groups=c)
    return F.silu(conv.view(c,n).t().contiguous())


def slot_conv_step(x, weight, bias, state, slots):
    """One token per row. Negative slots may repeat and never write the cache."""
    rows, channels = x.shape
    if (
        rows in (2, 4, 8) and channels == 24576 and bias is None and is_npu_arch35()
        and x.dtype == state.dtype == weight.dtype == torch.bfloat16
        and weight.shape == (channels, 4) and weight.is_contiguous()
        and state.ndim == 3 and state.shape[1:] == (channels, 3)
        and state.stride(1) == 1 and state.stride(2) == channels
        and slots.ndim == 1 and slots.numel() == rows and slots.dtype in (torch.int32, torch.int64)
    ):
        # Write channel-major history once. Keep native BF16 convolution,
        # rounding, SiLU and the original state for all unsupported layouts.
        # 8 rows require the 512 tile to fit the on-chip buffer.
        return _conv_windows(x, weight, state, slots, 512 if rows == 8 else 1024)
    taps = x.new_empty(rows, channels, 4)
    join_stores = rows in (1, 2, 4, 8) and channels == 24576 and is_npu_arch35()
    block = 512 if join_stores else 256
    if (join_stores and rows == 1 and bias is None and weight.shape == (channels, 4)
            and x.dtype == weight.dtype == state.dtype == torch.bfloat16
            and state.ndim == 3 and state.shape[1:] == (channels, 3)
            and state.stride(1) == 1 and state.stride(2) == channels):
        block = 2048
    _pack_and_advance[(rows, triton.cdiv(channels, block))](
        x, state, slots.contiguous(), taps, channels, *x.stride(), *state.stride(), block, join_stores
    )
    if (
        join_stores and rows in (2, 4, 8) and bias is None
        and x.dtype == state.dtype == weight.dtype == torch.bfloat16
        and weight.shape == (channels, 4) and weight.is_contiguous()
    ):
        # Each row is an independent four-tap window. A stride of four
        # keeps the windows disjoint, with one native BF16 result per slot.
        packed = taps.transpose(0, 1).contiguous().view(1, channels, 4 * rows)
        conv = F.conv1d(packed, weight.unsqueeze(1), stride=4, groups=channels)
        return F.silu(conv.view(channels, rows).t().contiguous())
    conv = F.conv1d(taps, weight.unsqueeze(1), bias, groups=channels)
    return F.silu(conv).squeeze(-1)


@triton.jit
def _one_token(Q, K, V, A, B, AL, DT, State, Slot, Out, scale, lower,
               qs: tl.constexpr, ks: tl.constexpr, vs: tl.constexpr, stride_a: tl.constexpr,
               stride_b: tl.constexpr, stride_state: tl.constexpr, BV: tl.constexpr,
               TRANSPOSE: tl.constexpr, GROUPED: tl.constexpr, TILED: tl.constexpr):
    # No packed sequence loop. The caller owns a dense one-row-per-slot decode grid.
    pid = tl.program_id(0)
    if GROUPED:
        seq = pid // (64 * (128 // BV))
        head = (pid // (128 // BV)) % 64
        tile = pid % (128 // BV)
    else:
        seq = (pid // 64) // (128 // BV)
        head = pid % 64
        tile = (pid // 64) % (128 // BV)
    kk = tl.arange(0, 128)
    vv = tile * BV + tl.arange(0, BV)
    key = head * 128 + kk
    val = head * 128 + vv
    slot = tl.load(Slot + seq).to(tl.int64)
    base = State + tl.maximum(slot, 0) * stride_state + head * 16384
    if TRANSPOSE:
        p = base + vv[:, None] * 128 + kk[None, :]
        h = tl.zeros((128, BV), tl.float32)
    elif TILED:
        p = base + tile * 4096 + kk[:, None] * 32 + tl.arange(0, 32)[None, :]
        h = tl.zeros((128, BV), tl.float32)
    else:
        p = base + vv[None, :] * 128 + kk[:, None]
        h = tl.zeros((128, BV), tl.float32)
    if slot >= 0:
        if TRANSPOSE:
            h += tl.trans(tl.load(p).to(tl.float32))
        else:
            h += tl.load(p).to(tl.float32)
    q = tl.load(Q + seq * qs + key).to(tl.float32)
    k = tl.load(K + seq * ks + key).to(tl.float32)
    v = tl.load(V + seq * vs + val).to(tl.float32)
    b = tl.load(B + seq * stride_b + head).to(tl.float32)
    a = tl.load(A + seq * stride_a + key).to(tl.float32)
    rate = tl.exp(tl.load(AL + head).to(tl.float32))
    bias = tl.load(DT + key).to(tl.float32)
    decay = tl.exp(lower * tl.sigmoid(rate * (a + bias)))
    beta = 1.0 / (1.0 + tl.exp(-b))
    q *= 1.0 / tl.sqrt(tl.sum(q * q) + 1e-6)
    k *= 1.0 / tl.sqrt(tl.sum(k * k) + 1e-6)
    q = q * scale
    h *= decay[:, None]
    v -= tl.sum(h * k[:, None], 0)
    v *= beta
    h += k[:, None] * v[None, :]
    out = tl.sum(h * q[:, None], 0)
    tl.store(Out + seq * 8192 + val, out.to(tl.bfloat16))
    if slot >= 0:
        if TRANSPOSE:
            tl.store(p, tl.trans(h))
        else:
            tl.store(p, h)


def single_step(q, k, v, gate, beta, al, dt, states, slots, lower, *, tiled=False):
    """One token per independent live slot. Fall through outside the measured layouts."""
    n = slots.numel()
    if not (
        (n in (1, 2, 4, 8) or (tiled and n > 0)) and lower == -5.0 and is_npu_arch35()
        and slots.is_contiguous() and slots.ndim == 1 and slots.dtype in (torch.int32, torch.int64)
        and q.shape == k.shape == v.shape == (1, n, 64, 128)
        and q.stride()[2:] == k.stride()[2:] == v.stride()[2:] == (128, 1)
        and q.dtype == k.dtype == v.dtype == gate.dtype == beta.dtype == torch.bfloat16
        and al.dtype == dt.dtype == states.dtype == torch.float32
        and al.numel() == 64 and dt.numel() == 8192 and al.is_contiguous() and dt.is_contiguous()
        and ((gate.shape == (1, n, 8192) and gate.stride(-1) == 1)
             or (gate.shape == q.shape and gate.stride()[2:] == (128, 1)))
        and beta.shape == (1, n, 64) and beta.stride(-1) == 1
        and states.shape[1:] == (64, 128, 128) and states.stride()[1:] == (16384, 128, 1)
    ):
        return None
    # Full TP16 with Attention DP16 uses local decode graphs of 1, 2 and 4.
    # Share the per-head preparation across two BV32 tiles without widening
    # the arithmetic tile or changing the reduction over the 128 keys.
    if tiled and n in (1, 2, 3, 4):
        return pair32(q, k, v, gate, beta, al, dt, states, slots, lower, prepared=n == 4)
    if n in (2, 4, 8):
        return decode_values_32(q, k, v, gate, beta, al, dt, states, slots, norm=True, tiled=tiled)
    bv = 32
    out = torch.empty(v.shape, dtype=v.dtype, device=v.device)
    _one_token[(n * 64 * (128 // bv),)](
        q, k, v, gate, beta, al, dt, states, slots, out, 128 ** -0.5, lower,
        q.stride(1), k.stride(1), v.stride(1), gate.stride(1) if gate.ndim == 4 else gate.stride(-2),
        beta.stride(-2), states.stride(0), bv, False, True, tiled, num_warps=1, num_stages=1,
    )
    return out


@triton.jit
def _kda_prepare_32(Q, K, A, B, AL, DT, QV, KV, G, P, scale, lower,
                    qs: tl.constexpr, ks: tl.constexpr, gs: tl.constexpr,
                    bs: tl.constexpr, NORM: tl.constexpr):
    pid = tl.program_id(0)
    head = pid % 64
    t = pid // 64
    key = head * 128 + tl.arange(0, 128)
    a = tl.load(A + t * gs + key).to(tl.float32)
    b = tl.load(B + t * bs + head).to(tl.float32)
    rate = tl.exp(tl.load(AL + head).to(tl.float32))
    bias = tl.load(DT + key).to(tl.float32)
    decay = tl.exp(lower * tl.sigmoid(rate * (a + bias)))
    beta = 1.0 / (1.0 + tl.exp(-b))
    tl.store(G + t * 8192 + key, decay)
    tl.store(P + pid, beta)
    if NORM:
        q = tl.load(Q + t * qs + key).to(tl.float32)
        k = tl.load(K + t * ks + key).to(tl.float32)
        q *= 1.0 / tl.sqrt(tl.sum(q * q) + 1e-6)
        k *= 1.0 / tl.sqrt(tl.sum(k * k) + 1e-6)
        tl.store(QV + t * 8192 + key, q * scale)
        tl.store(KV + t * 8192 + key, k)


@triton.jit
def _kda_carry_32(h, q, k, v, decay, beta, scale, NORM: tl.constexpr):
    if not NORM:
        q *= 1.0 / tl.sqrt(tl.sum(q * q) + 1e-6)
        k *= 1.0 / tl.sqrt(tl.sum(k * k) + 1e-6)
        q = q * scale
    h *= decay[:, None]
    v -= tl.sum(h * k[:, None], 0)
    v *= beta
    h += k[:, None] * v[None, :]
    return h, tl.sum(h * q[:, None], 0)


@triton.jit
def _kda_decode_32(Q, K, V, G, P, State, Slots, Out, scale, qs: tl.constexpr,
                   ks: tl.constexpr, vs: tl.constexpr, ss: tl.constexpr, NORM: tl.constexpr, TILED: tl.constexpr):
    pid = tl.program_id(0)
    t = pid // 256
    head = (pid // 4) % 64
    key = head * 128 + tl.arange(0, 128)
    value = (pid % 4) * 32 + head * 128 + tl.arange(0, 32)
    slot = tl.load(Slots + t).to(tl.int64)
    pos = State + tl.maximum(slot, 0) * ss + head * 16384
    if TILED:
        mem = pos + (pid % 4) * 4096 + tl.arange(0, 128)[:, None] * 32 + tl.arange(0, 32)[None, :]
    else:
        mem = pos + ((pid % 4) * 32 + tl.arange(0, 32))[None, :] * 128 + tl.arange(0, 128)[:, None]
    h = tl.zeros((128, 32), tl.float32)
    if slot >= 0:
        h += tl.load(mem).to(tl.float32)
    q = tl.load(Q + t * qs + key).to(tl.float32)
    k = tl.load(K + t * ks + key).to(tl.float32)
    v = tl.load(V + t * vs + value).to(tl.float32)
    g = tl.load(G + t * 8192 + key)
    b = tl.load(P + t * 64 + head)
    h, y = _kda_carry_32(h, q, k, v, g, b, scale, NORM)
    tl.store(Out + t * 8192 + value, y.to(tl.bfloat16))
    if slot >= 0:
        tl.store(mem, h)


def _gate_values_32(q, k, gate, beta, a_log, dt_bias, norm):
    n = q.shape[1]
    # Reused by the four independent value tiles. Preserve the FP32 intermediates.
    values = torch.empty((3 if norm else 1, 1, n, 64, 128), device=q.device, dtype=torch.float32)
    g = values[0]
    mix = torch.empty((n, 64), device=q.device, dtype=torch.float32)
    qs, ks = (values[1], values[2]) if norm else (q, k)
    _kda_prepare_32[(n * 64,)](
        q, k, gate, beta, a_log, dt_bias, qs, ks, g, mix, 128 ** -0.5, -5.0,
        q.stride(1), k.stride(1), gate.stride(1), beta.stride(1), norm,
        num_warps=1, num_stages=1,
    )
    return qs, ks, g, mix


def decode_values_32(q, k, v, gate, beta, a_log, dt_bias, state, slots, norm, *, tiled=False):
    q, k, g, mix = _gate_values_32(q, k, gate, beta, a_log, dt_bias, norm)
    out = v.new_empty(v.shape)
    _kda_decode_32[(slots.numel() * 256,)](
        q, k, v, g, mix, state, slots, out, 128 ** -0.5, q.stride(1),
        k.stride(1), v.stride(1), state.stride(0), norm, tiled, num_warps=1, num_stages=1,
    )
    return out


@triton.jit
def _kda_pair32(Q, K, V, A, B, AL, DT, State, Slot, Out, scale, lower,
                qs: tl.constexpr, ks: tl.constexpr, vs: tl.constexpr, stride_a: tl.constexpr,
                stride_b: tl.constexpr, stride_state: tl.constexpr, PREPARED: tl.constexpr):
    # Two independent BV32 blocks use one common set of normalized keys and gates.
    pid = tl.program_id(0)
    seq = pid // 128
    head = (pid // 2) % 64
    kk = tl.arange(0, 128)
    key = head * 128 + kk
    slot = tl.load(Slot + seq).to(tl.int64)
    base = State + tl.maximum(slot, 0) * stride_state + head * 16384
    q = tl.load(Q + seq * qs + key).to(tl.float32)
    k = tl.load(K + seq * ks + key).to(tl.float32)
    b = tl.load(B + seq * stride_b + head).to(tl.float32)
    a = tl.load(A + seq * stride_a + key).to(tl.float32)
    if PREPARED:
        decay = a
        beta = b
    else:
        rate = tl.exp(tl.load(AL + head).to(tl.float32))
        bias = tl.load(DT + key).to(tl.float32)
        decay = tl.exp(lower * tl.sigmoid(rate * (a + bias)))
        beta = 1.0 / (1.0 + tl.exp(-b))
        q *= 1.0 / tl.sqrt(tl.sum(q * q) + 1e-6)
        k *= 1.0 / tl.sqrt(tl.sum(k * k) + 1e-6)
        q = q * scale
    for lane in tl.static_range(2):
        tile = (pid % 2) * 2 + lane
        val = head * 128 + tile * 32 + tl.arange(0, 32)
        p = base + tile * 4096 + kk[:, None] * 32 + tl.arange(0, 32)[None, :]
        h = tl.zeros((128, 32), tl.float32)
        if slot >= 0:
            h += tl.load(p).to(tl.float32)
        v = tl.load(V + seq * vs + val).to(tl.float32)
        h, y = _kda_carry_32(h, q, k, v, decay, beta, scale, True)
        tl.store(Out + seq * 8192 + val, y.to(tl.bfloat16))
        if slot >= 0:
            tl.store(p, h)


def pair32(q, k, v, gate, beta, al, dt, states, slots, lower, prepared):
    n = slots.numel()
    if prepared:
        q, k, gate, beta = _gate_values_32(q, k, gate, beta, al, dt, True)
    out = torch.empty(v.shape, dtype=v.dtype, device=v.device)
    _kda_pair32[(n * 128,)](
        q, k, v, gate, beta, al, dt, states, slots, out, 128 ** -0.5, lower,
        q.stride(1), k.stride(1), v.stride(1), gate.stride(1),
        beta.stride(-2), states.stride(0), prepared, num_warps=1, num_stages=1,
    )
    return out

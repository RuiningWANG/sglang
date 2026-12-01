"""Gather four convolution taps per channel and advance independent decode slots."""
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


def slot_conv_step(x, weight, bias, state, slots):
    """One token per row. Negative slots may repeat and never write the cache."""
    rows, channels = x.shape
    taps = x.new_empty(rows, channels, 4)
    join_stores = rows in (2, 4) and channels == 24576 and is_npu_arch35()
    block = 512 if join_stores else 256
    _pack_and_advance[(rows, triton.cdiv(channels, block))](
        x, state, slots.contiguous(), taps, channels, *x.stride(), *state.stride(), block, join_stores
    )
    conv = F.conv1d(taps, weight.unsqueeze(1), bias, groups=channels)
    return F.silu(conv).squeeze(-1)

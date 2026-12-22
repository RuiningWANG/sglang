"""MurmurHash for the contiguous vocabulary indices used by seeded sampling."""

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.sampling.murmur_hash import fmix32


@triton.jit
def _mix32(h, key):
    k = (key.to(tl.uint32) * 0xCC9E2D51).to(tl.uint32)
    k = ((k << 15) | (k >> 17)).to(tl.uint32)
    h = (h ^ (k * 0x1B873593)).to(tl.uint32)
    h = ((h << 13) | (h >> 19)).to(tl.uint32)
    return (h * 5 + 0xE6546B64).to(tl.uint32)


@triton.jit
def _vocab_hash(seed, positions, output, ncols: tl.constexpr, tile: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * tile + tl.arange(0, tile)
    key = tl.load(seed + row).to(tl.uint64)
    lo = key.to(tl.uint32)
    hi = (key >> 32).to(tl.uint32)
    pos = tl.load(positions + row).to(tl.uint32)
    h = _mix32(0, lo)
    h = _mix32(h, hi)
    h = _mix32(h, pos)
    h = _mix32(h, col.to(tl.uint32))
    tl.store(output + row * ncols + col, fmix32(h ^ 16), mask=col < ncols)


def vocab_hash(seed, positions, ncols):
    tile = 2048
    assert seed.ndim == 1 and seed.shape == positions.shape and seed.is_contiguous() and positions.is_contiguous()
    output = torch.empty((seed.numel(), ncols), device=seed.device, dtype=torch.uint32)
    _vocab_hash[(seed.numel(), triton.cdiv(ncols, tile))](seed, positions, output, ncols, tile)
    return output

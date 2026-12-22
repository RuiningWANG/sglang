"""NPU decode kernel for rank-major BF16 MoE partials."""

import triton
import triton.language as tl


# Partial prefill rows vary with input length. Keep the EP rank count
# static, preserving the order and FP32 rounding of each individual add.
@triton.jit(do_not_specialize=["width"])
def _sum_in_rank_order(x, output, width, ranks: tl.constexpr, tile: tl.constexpr):
    index = tl.program_id(0) * tile + tl.arange(0, tile)
    live = index < width
    acc = tl.load(x + index, live, other=0).to(tl.float32)
    for rank in tl.static_range(1, ranks):
        acc = acc + tl.load(x + rank * width + index, live, other=0).to(tl.float32)
    tl.store(output + index, acc.to(tl.bfloat16), live)


def sum_into(received, output):
    width = output.numel()
    tile = 512
    _sum_in_rank_order[(triton.cdiv(width, tile),)](
        received, output, width, received.shape[0], tile, enable_fp_fusion=False
    )

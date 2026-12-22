"""Reduce BF16 MoE partials in one source-rank order after exchanging token slices."""
import torch
import torch.distributed as dist


def reduce_rank_order(partials, sizes, group, output=None):
    world=group.size()
    rank=group.rank()
    if len(sizes)!=world or sum(sizes)!=partials.shape[0]:
        raise ValueError('MoE split sizes do not match the EP rank group')
    local_rows=sizes[rank]
    shape=partials.shape[1:]
    slices=partials.new_empty((world*local_rows,*shape))
    dist.all_to_all_single(
        slices,partials.contiguous(),output_split_sizes=[local_rows]*world,
        input_split_sizes=sizes,group=group,
    )
    received=slices.reshape(world,local_rows,*shape)
    if (output is not None and partials.device.type == 'npu'
            and partials.dtype == torch.bfloat16 and world in (2, 16)
            and 0 < local_rows <= 32 and output.is_contiguous()
            and output.shape == received.shape[1:] and output.dtype == partials.dtype):
        from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
        if is_npu_arch35():
            from sglang.srt.zero_mismatch.ordered_sum_npu import sum_into
            sum_into(received, output)
            return output
    total=received[0].float()
    for source in received[1:]:
        total.add_(source.float())
    result = total.to(partials.dtype)
    if output is None:
        return result
    return output.copy_(result)

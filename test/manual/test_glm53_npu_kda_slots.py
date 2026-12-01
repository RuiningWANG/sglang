"""Bitwise regression for GLM-5.3 NPU recurrent state and negative padding slots."""
import pytest
import torch

torch_npu = pytest.importorskip("torch_npu")
pytestmark = pytest.mark.skipif(not torch.npu.is_available(), reason="requires an Ascend NPU")


@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize("with_bias", [False, True])
def test_decode_after_prefix(graph, with_bias):
    from sglang.srt.layers.attention.linear.kda_backend import _static_kda_conv_step
    from sglang.srt.layers.attention.linear.kda_slot_conv import slot_conv_step
    from sglang.srt.layers.attention.linear.kernels.kda_triton import TritonKDAKernel

    torch_npu.npu.set_deterministic_level(3)
    torch.manual_seed(1201)
    device, bf16 = "npu", torch.bfloat16
    heads, dim, rows = 64, 128, 4
    channels = 3 * heads * dim
    def rand(*shape, dtype=bf16):
        return (torch.randn(shape, device=device, dtype=torch.float32) * .25).to(dtype)

    w = rand(channels, 4)
    bias = rand(channels) if with_bias else None
    # A non-contiguous cache view matches the production [slot, history, channel] backing.
    history = rand(7, 3, channels).transpose(1, 2)
    hidden = rand(7, heads, dim, dim, dtype=torch.float32)
    gate_param = rand(heads, dtype=torch.float32)
    dt = rand(heads * dim, dtype=torch.float32)
    offsets = torch.arange(rows + 1, device=device, dtype=torch.int32)
    slots = torch.tensor([0, 3, 2, 4], device=device, dtype=torch.int32)
    decode = TritonKDAKernel().decode
    x, g, beta = rand(rows, channels), rand(1, rows, heads*dim), rand(1, rows, heads)
    def step(state, recurrent, serial):
        if serial:
            values = torch.cat([_static_kda_conv_step(x[i:i+1], w, bias, state,
                                slots[i:i+1], offsets[:2]) for i in range(rows)])
        else:
            values = slot_conv_step(x, w, bias, state, slots)
        q,k,v = [t.reshape(1, rows, heads, dim) for t in values.chunk(3, -1)]
        kw = dict(A_log=gate_param, dt_bias=dt, ssm_states=recurrent, lower_bound=-5.)
        if serial:
            outputs = [decode(*[t[:,i:i+1].contiguous() for t in (q,k,v,g,beta)],
                       cache_indices=slots[i:i+1], query_start_loc=offsets[:2], **kw)
                       for i in range(rows)]
            return values, torch.cat(outputs,1)
        return values, decode(q,k,v,g,beta,cache_indices=slots,query_start_loc=offsets,**kw)

    for _ in range(3):
        x.copy_(rand(rows, channels));step(history,hidden,True)
    # Resume from identical prefix snapshots, including slots untouched by the next batch.
    reference, expected_state = history.clone(), hidden.clone()
    actual, actual_state = history.clone(), hidden.clone()
    if graph:
        stream = torch.npu.Stream()
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            for _ in range(3): step(actual,actual_state,False)
        torch.npu.synchronize()
        capture = torch.npu.NPUGraph()
        with torch.npu.graph(capture, stream=stream, auto_dispatch_capture=True):
            result = step(actual,actual_state,False)
        actual.copy_(history);actual_state.copy_(hidden)
    for ids in ([2,0,3,4],[-1,0,-1,3],[-1,-1,-1,-1],[0,4,2,3]):
        slots.copy_(torch.tensor(ids,device=device,dtype=torch.int32))
        x.copy_(rand(rows,channels));g.copy_(rand(*g.shape));beta.copy_(rand(*beta.shape))
        oracle = step(reference,expected_state,True)
        if graph: capture.replay()
        else: result = step(actual,actual_state,False)
        for a,b in zip((*oracle,reference,expected_state),(*result,actual,actual_state)):
            dtype = torch.int16 if a.dtype == bf16 else torch.int32
            assert torch.equal(a.contiguous().view(dtype), b.contiguous().view(dtype))

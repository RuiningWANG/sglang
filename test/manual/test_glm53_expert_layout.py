from types import SimpleNamespace

import pytest
import torch

from sglang.srt.zero_mismatch import moe_layout


@pytest.mark.parametrize(
    ("tp", "dp", "ep", "local_experts", "expected"),
    [(2, 2, 2, 144, True), (16, 16, 16, 18, True), (2, 2, 2, 18, False),
     (16, 16, 16, 144, False), (2, 1, 2, 144, False), (4, 4, 4, 72, False)],
)
def test_rank_local_experts(monkeypatch, tp, dp, ep, local_experts, expected):
    parallel = SimpleNamespace(tp_size=tp, attn_dp_size=dp, moe_ep_size=ep,
                               moe_tp_size=1, dwdp_size=1)
    config = SimpleNamespace(num_experts=288, num_local_experts=local_experts,
                             top_k=8, num_fused_shared_experts=0,
                             params_dtype=torch.bfloat16,
                             apply_router_weight_on_input=False, no_combine=False)
    monkeypatch.setattr(moe_layout, "enabled", lambda: True)
    assert moe_layout.use_local_ep16(config, parallel) is expected
    monkeypatch.setattr(moe_layout, "enabled", lambda: False)
    assert not moe_layout.use_local_ep16(config, parallel)

# SPDX-License-Identifier: MIT
# Copyright (c) 2026 ATOM Project Contributors
"""CPU coverage of EPLB's deterministic slot assignments."""

import torch
from aiter_stub import atom_without_aiter

with atom_without_aiter() as _load:
    eplb = _load("atom.model_ops.eplb")


def test_pack_ties_and_capacity():
    # Row 0 reaches equal load at counts (3, 2). The next zero goes to
    # pack 1, then pack 0 wins the tie on ID. In row 1 the lighter pack
    # fills first and cannot take any of the three remaining experts.
    pack, slot = eplb.balanced_packing(
        torch.tensor([[9, 6, 5, 1, 1, 0, 0, 0], [100, 6, 5, 4, 3, 2, 1, 0]]),
        num_packs=2,
    )
    assert pack.tolist() == [[0, 1, 1, 0, 0, 1, 0, 1], [0, 1, 1, 1, 1, 0, 0, 0]]
    assert slot.tolist() == [[0, 0, 1, 1, 2, 2, 3, 3], [0, 0, 1, 2, 3, 1, 2, 3]]


def test_biased_placement_packs_cold_replicas_after_hot_slots():
    p2l, l2p, counts = eplb.rebalance_experts(
        torch.tensor([[100, 9, 6, 5, 1, 1, 0, 0]]),
        num_physical=10,
        num_groups=1,
        num_nodes=1,
        num_gpus=2,
        enable_hierarchical=False,
        policy=eplb.resolve_placement_policy("biased"),
    )
    # Expert 0 occupies each GPU's first slot. Expert 1 gets the spare
    # cold replica, and its replica order differs from physical order.
    assert p2l.tolist() == [[0, 2, 1, 5, 7, 0, 3, 1, 4, 6]]
    assert l2p[0, :2].tolist() == [[0, 5], [7, 2]]
    assert counts.tolist() == [[2, 2, 1, 1, 1, 1, 1, 1]]

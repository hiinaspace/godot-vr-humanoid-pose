"""StreamSampler: with fixed slots, xs_frac is the share of trained frames, not of clip starts."""

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from validation.sprint import train as T


def xsens_share(fixed):
    length = torch.tensor([600] * 20 + [18000] * 4)  # short CMU clips, long Xsens clips
    start = torch.cumsum(length, 0) - length
    cidx = torch.repeat_interleave(torch.arange(24), length)
    st: Any = SimpleNamespace(dev="cpu", start_dev=start, length_dev=length, cidx=cidx)
    st.cstart = start[cidx]
    st.range = {0: (0, 12000), 1: (12000, 84000)}
    st.sample = lambda bs, xs, gen: T.Store.sample(st, bs, xs, gen)
    st.sample_source = lambda bs, src, gen: T.Store.sample_source(st, bs, src, gen)
    s = T.StreamSampler(st, 32, 240, 0.5, 0.05, torch.Generator().manual_seed(0), fixed)
    n = [0, 0]
    for _ in range(3000):
        _, valid, _ = s.next()
        xs = s.cl >= 20
        n[0] += int(valid[~xs].sum())
        n[1] += int(valid[xs].sum())
    return n[1] / sum(n)


def test_default_is_dominated_by_long_clips():
    assert xsens_share(False) > 0.9


def test_fixed_slots_balance_frames():
    assert xsens_share(True) == pytest.approx(0.5, abs=0.12)


def test_three_sources_get_their_share_of_frames():
    length = torch.tensor([600] * 20 + [18000] * 4 + [6000] * 3)
    start = torch.cumsum(length, 0) - length
    cidx = torch.repeat_interleave(torch.arange(27), length)
    st: Any = SimpleNamespace(dev="cpu", start_dev=start, length_dev=length, cidx=cidx)
    st.cstart = start[cidx]
    st.range = {0: (0, 12000), 1: (12000, 84000), 2: (84000, 102000)}
    st.sample = lambda bs, xs, gen: T.Store.sample(st, bs, xs, gen)
    st.sample_source = lambda bs, src, gen: T.Store.sample_source(st, bs, src, gen)
    gen = torch.Generator().manual_seed(0)
    s = T.StreamSampler(st, 32, 240, 0.35, 0.05, gen, True, robo_frac=0.3)
    n = torch.zeros(3)
    for _ in range(3000):
        _, valid, _ = s.next()
        src = (s.cl >= 20).long() + (s.cl >= 24).long()
        n.index_add_(0, src, valid.sum(1).float())
    share = (n / n.sum()).tolist()
    assert share == pytest.approx([0.35, 0.35, 0.3], abs=0.08)


def test_robo_share_needs_fixed_slots():
    with pytest.raises(ValueError, match="fixed_slots"):
        T.StreamSampler(SimpleNamespace(dev="cpu"), 32, 240, 0.3, 0.05, None, False, 0.3)  # ty:ignore[invalid-argument-type]


def test_contact_height_can_differ_per_clip():
    p = np.zeros((40, 14, 3), np.float32)
    p[10:20, T.FEET, 1] = 0.12  # both clips: ankles up on tucked toes, not moving
    p[30:40, T.FEET, 1] = 0.12
    c = T.contact_labels(p, [0, 20], [20, 20], np.array([T.CONTACT_H, T.CONTACT_H_KNEEL]))
    assert c[10:20].sum() == 0 and c[30:40].all()

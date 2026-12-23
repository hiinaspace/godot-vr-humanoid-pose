"""StreamSampler: with fixed slots, xs_frac is the share of trained frames, not of clip starts."""

from types import SimpleNamespace
from typing import Any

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

"""Replay recorded mirror sessions: turning planted feet, shoes that touch, time per step.

    CUDA_VISIBLE_DEVICES= uv run python -m validation.sprint.mirror_replay [--model X.onnx]

The first rows are recorded people (CMU, unseen people of the person split) by the same definitions.
The feet of a session are what the mirror drew; its shoe is 25 x 8.5 cm, 5.5 cm ahead of the ankle.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
from typing import Any

import numpy as np

from validation.sprint import conventions as C
from validation.vr_pose_validation import live_capture as LC
from validation.vr_pose_validation.learned_estimator import LearnedEstimator

FEET = (C.J["left_foot"], C.J["right_foot"])
U = np.linspace(0, 1, 9)
WIDTH, HALF, AHEAD, THICK = 0.085, 0.0825, 0.055, 0.07


def runs(m):
    return np.flatnonzero(np.diff(np.r_[0, m.astype(int), 0])).reshape(-1, 2)


def overlap(feet, yaw):
    """Per frame: do the two shoes touch?"""
    lines = []
    for f, y in zip(feet, yaw, strict=True):
        d = np.stack([np.sin(y), np.cos(y)], -1)[:, None]
        lines.append(f[:, None, [0, 2]] + d * (AHEAD + HALF * (2 * U - 1))[None, :, None])
    gap = np.linalg.norm(lines[0][:, :, None] - lines[1][:, None], axis=-1).min((1, 2))
    return (gap < WIDTH) & (abs(feet[0][:, 1] - feet[1][:, 1]) < THICK)


def steps(f, fps=60.0):
    """(length, time) of every stretch in which a foot moves faster than 0.3 m/s."""
    k = 2
    v = np.hypot(*(f[k:] - f[:-k])[:, [0, 2]].T) * fps / k
    out = []
    for a, b in runs(v > 0.3):
        d = float(np.hypot(*(f[min(b + k, len(f) - 1)] - f[a])[[0, 2]]))
        if a > 0 and b < len(v) and d > 0.05:
            out.append((d, (b - a) / fps))
    return out


def yaw_of(q):
    x, y, z, w = q
    return math.atan2(2 * (x * z + y * w), 1 - 2 * (x * x + y * y))


class _Keep:
    """Passes estimates through and keeps the last one with its types intact."""

    def __init__(self, est):
        self.est = est
        self.last: Any = None

    def estimate(self, *a):
        self.last = self.est.estimate(*a)
        return self.last


def replay(path, model):
    """time, two feet [3], yaw of both feet, mode of both feet, body mode."""
    est = LearnedEstimator(model_path=model, stats_every=0)
    keep, rows = _Keep(est), []
    for line in open(path):
        m = json.loads(line)
        if m.get("type") == "reset_estimator":
            est.reset()
        if "sample" not in m:
            continue
        LC._estimate_frame_from_message(m, keep)  # ty:ignore[invalid-argument-type]
        g = [keep.last.joints[n].transform for n in ("left_foot", "right_foot")]
        c = est.rt.body.ctl
        yaws = (yaw_of(x.rotation) for x in g)
        modes = (c.feet[0].mode, c.feet[1].mode, c.body)
        rows.append([keep.last.timestamp_seconds, *g[0].position, *g[1].position, *yaws, *modes])
    return np.array(rows)


def show(name, st, ov, minutes, extra=""):
    s, q = np.array(st), []
    for a, b in ((0.15, 0.35), (0.35, 0.70)):
        x = s[(s[:, 0] >= a) & (s[:, 0] < b), 1]
        q.append(
            f"{a * 100:.0f}-{b * 100:.0f} cm {np.median(x):.2f} s (n={len(x)})" if len(x) else ""
        )
    print(
        f"{name:18s} {minutes:5.1f} min | steps {len(s) / minutes:4.0f}/min, {', '.join(q)} | "
        f"shoes touch {ov.mean() * 100:4.1f} % of time, {len(runs(ov)) / minutes:4.1f}/min{extra}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=".cache/runtime/live.onnx")
    ap.add_argument("--sessions", default=".cache/mirror-sessions/20261229-*/*/raw_messages.ndjson")
    args = ap.parse_args()

    import torch

    from validation.sprint.published import load
    from validation.sprint.train import sixd2mat

    d, a = load("person", "val")
    st, ov = [], []
    for s, n in zip(d["start"], d["length"], strict=True):
        p = np.asarray(a["pos"][s : s + n])
        g = sixd2mat(torch.from_numpy(np.array(a["rot6"][s : s + n])).float()).numpy()
        for j in range(1, C.NJ):  # rot6 is relative to the parent joint
            g[:, j] = g[:, C.PARENT[j]] @ g[:, j]
        yaw = [np.arctan2(g[:, k, 0, 2], g[:, k, 2, 2]) for k in FEET]
        y = p[:, C.J["head"], 1]
        up = y > 0.8 * np.percentile(y, 95)
        for k in FEET:
            st += steps(p[:, k])
        ov.append((overlap([p[:, k] for k in FEET], yaw) & up)[up])
    ov = np.concatenate(ov)
    show("recorded people", st, ov, sum(d["length"]) / 3600)
    for path in sorted(glob.glob(args.sessions)):
        x = replay(path, args.model)
        t, yaw, up = x[:, 0], np.unwrap(x[:, 7:9], axis=0), x[:, 11] == 0
        g = np.arange(t[0], t[-1], 1 / 60)
        st, turn = [], []
        for k in (0, 1):
            st += steps(np.stack([np.interp(g, t, x[:, 1 + 3 * k + i]) for i in range(3)], 1))
            for a0, b0 in runs((x[:, 9 + k] == 0) & up):
                if t[b0 - 1] - t[a0] > 0.3:
                    turn.append(np.degrees(np.ptp(yaw[a0:b0, k])))
        both = overlap([x[:, 1:4], x[:, 4:7]], [x[:, 7], x[:, 8]]) & up
        q = np.array(turn)
        extra = (
            f" | planted foot turns {np.median(q):.0f} deg (median), "
            f"over 15 deg in {np.mean(q > 15) * 100:.0f} % of {len(q)} plants"
        )
        show(path.split("/")[-3], st, both, (t[-1] - t[0]) / 60, extra)


if __name__ == "__main__":
    main()

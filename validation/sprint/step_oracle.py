"""How much could a perfect next-footstep prediction help? No training (ROUNDS.md Round 7).

    uv run python -m validation.sprint.step_oracle --raw .cache/feet/flag/cmu [--every N]

The controller is handed, per foot and frame, the landing point the REAL foot reaches next and, in
the rows with a time, the seconds until then. This reads the future; nothing here can ship.
``blur`` rows move the true points by that many cm on average (one draw per step), to find how
good a predictor would have to be.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from validation.sprint import conventions as C
from validation.sprint import feet as F
from validation.sprint import feet_eval as FE
from validation.sprint import rest as R

FPS = C.FPS
HORIZON = 1.0  # s: a landing further away than this is not announced
STAY = 9.0  # s "until landing" that means: no step coming


def scorer_steps(gt, z):
    """[(start, end)] per foot, the scorer's own definition of a step."""
    return FE.step_spans(gt[:, FE.FEET])


def label_steps(gt, z):
    """The same from contact labels: contact begins > 8 cm from where the last contact ended."""
    f = gt[:, FE.FEET]
    v = FE.hspeed(f)
    on = (f[..., 1] < float(z["floor"]) + FE.O2.CONTACT_H) & (v < FE.O2.CONTACT_V * 100)
    out = []
    for k in (0, 1):
        r = [x for x in FE.runs(on[:, k]) if x[1] - x[0] >= 3]
        out.append(
            [
                (a[1], b[0])
                for a, b in zip(r[:-1], r[1:], strict=True)
                if np.linalg.norm((f[b[0], k] - f[a[1] - 1, k])[[0, 2]]) >= 0.08
            ]
        )
    return out


def make_plan(gt, spans, time, blur=0.0, seed=0):
    rng = np.random.default_rng(seed)
    n, f = len(gt), gt[:, FE.FEET]
    plan = [[(None, None, None)] * 2 for _ in range(n)]
    for k in (0, 1):
        stay = tuple(f[0, k, [0, 2]])
        t = 0
        for _, e in [*spans[k], (n, n + 10**6)]:
            p = stay
            if e < n:  # a 2D normal of this sigma has mean length ``blur``
                p = tuple(f[e, k, [0, 2]] + rng.normal(0, blur / np.sqrt(np.pi / 2), 2))
            while t < min(e + 1, n):
                if e < n and t >= e - HORIZON * FPS:
                    plan[t][k] = (float(p[0]), float(p[1]), (e - t) / FPS if time else None)
                elif time:
                    plan[t][k] = (float(stay[0]), float(stay[1]), STAY)
                t += 1
            stay = p
    return plan


def shown(z, plan, cfg):
    x = z["inputs"].astype(float)
    hands, ok = np.stack([x[:, 7:10], x[:, 14:17]], 1), x[:, 22:24] > 0.5
    rot, root, L = z["rot"].astype(float), z["root"].astype(float), z["lengths"]
    args = (z["contact"], float(z["floor"]), FE.stand_head(z), F.FeetConfig(**cfg), hands, ok)
    return R.fk(F.run_clip(rot, root, L, *args, plan=plan), root, L)


ROWS = {
    "now": None,
    "where": (scorer_steps, False, 0.0),
    "where+when": (scorer_steps, True, 0.0),
    "labels": (label_steps, True, 0.0),
    "blur10": (scorer_steps, True, 0.10),
    "blur15": (scorer_steps, True, 0.15),
    "blur20": (scorer_steps, True, 0.20),
}


def shared(feet, base, real, sel):
    """[(cm, cm)] landing error of ``feet`` and ``base`` on the real steps both answer."""
    out = []
    a, b, g = FE.step_spans(feet), FE.step_spans(base), FE.step_spans(real)
    pairs = zip(FE.answer_steps(a, g), FE.answer_steps(b, g), strict=True)
    for k, (ma, mb) in enumerate(pairs):
        da = dict(ma)
        for r, y in mb:
            if r in da and sel[r[0]]:
                q = real[r[1], k]
                ends = ((feet, da[r][1]), (base, y[1]))
                out.append([100 * np.linalg.norm((p[e, k] - q)[[0, 2]]) for p, e in ends])
    return out


def job(path):
    z = dict(np.load(path))
    gt, floor, stand = z["gt"].astype(float), float(z["floor"]), FE.stand_head(z)
    if len(gt) < 60:
        return {}
    sel = FE.slices(gt, floor, stand, FE.O3.valid_mask(gt))["walk"]
    out, base = {}, None
    for name, row in ROWS.items():
        plan = None if row is None else make_plan(gt, row[0](gt, z), *row[1:])
        pos = shown(z, plan, {})
        base = pos if base is None else base
        m = FE.measure(pos, gt, floor, stand)
        out[name] = (m, shared(pos[:, FE.FEET], base[:, FE.FEET], gt[:, FE.FEET], sel))
    return out


COLS = "land land90 shared now@sh matched stepF1 steps prelean swing hang foot body".split()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--sets", nargs="+", default=["cmu_val"])
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    files = [f for s in a.sets for f in sorted((a.raw / s).glob("*.npz"))][:: a.every]
    acc: dict = defaultdict(list)
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(job, files):
            for k, v in r.items():
                acc[k].append(v)
    res = {}
    print(f"{'':12s}" + "".join(f"{c:>9s}" for c in COLS))
    for name, v in acc.items():
        w = [m["walk"] for m, _ in v if "walk" in m]
        al = [m["all"] for m, _ in v if "all" in m]
        t = lambda ms, k: sum(m[k] for m in ms)  # noqa: E731
        s = np.array([x for _, q in v for x in q])
        n = t(al, "n")
        row = [
            FE.pct(w, "land", 50),
            FE.pct(w, "land", 90),
            *np.median(s, 0),
            sum(len(m["late"]) for m in w) / t(w, "n_real"),
            2 * t(w, "hit") / (t(w, "sp") + t(w, "sg")),
            t(w, "sp") / t(w, "sg"),
            FE.pct(w, "prelean", 50),
            t(al, "swing") / (n / FPS / 60),
            t(al, "hang") / (t(al, "hang_n") / FPS / 60),
            t(w, "foot") / t(w, "n"),
            t(al, "full") / n,
        ]
        res[name] = dict(zip(COLS, map(float, row), strict=True), real_steps=t(w, "n_real"))
        print(f"{name:12s}" + "".join(f"{x:9.2f}" for x in row), flush=True)
    if a.json:
        a.json.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

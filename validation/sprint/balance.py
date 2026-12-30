"""Is the shown body balanced like a person? Upright frames, typical and active cmu_val clips.

    uv run python -m validation.sprint.balance --raw DIR [--half 0|1]

com   : cm the ground point of the centre of mass lies outside the shoes that stand on the floor
        (their convex hull; negative = inside), 50th and 95th percentile
xcom  : the same for the capture point, com + velocity * sqrt(height / g)
out   : share of slow frames (hips < 0.3 m/s) with the centre of mass more than 3 cm outside
load  : how far the centre of mass sits towards one foot while both stand: 0 middle, 1 over an ankle
sway  : cm/s side-to-side speed of the hips while both feet stand
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from validation.sprint import conventions as C
from validation.sprint import feet as F
from validation.sprint import feet_eval as FE
from validation.sprint import rest as R

J = C.J
# Share of body mass, and the two joints between which its centre lies (Winter, rounded).
PARTS = [("chest", "head", 0.08, 1.0), ("hips", "chest", 0.497, 0.55)]
for s in ("left_", "right_"):
    PARTS += [
        (s + "shoulder", s + "elbow", 0.028, 0.44),
        (s + "elbow", s + "hand", 0.022, 0.68),
        ("hips", s + "knee", 0.10, 0.45),
        (s + "knee", s + "foot", 0.061, 0.6),
    ]


def com(p):
    m = sum(x[2] for x in PARTS)
    return sum(w * (p[:, J[a]] + u * (p[:, J[b]] - p[:, J[a]])) for a, b, w, u in PARTS) / m


def outside(q, pts):
    """Signed distance of q from the convex hull of pts (2-D), positive outside."""
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

    def half(ps):
        h: list = []
        for x in ps:
            while len(h) > 1 and np.linalg.det([h[-1] - h[-2], x - h[-1]]) <= 0:
                h.pop()
            h.append(x)
        return h[:-1]

    h = np.array(half(pts) + half(pts[::-1]))
    d = np.roll(h, -1, 0) - h
    n = np.stack([d[:, 1], -d[:, 0]], 1) / np.maximum(np.linalg.norm(d, axis=1), 1e-9)[:, None]
    side = np.sum((q - h) * n, 1)
    if side.max() <= 0:
        return float(side.max())
    u = np.clip(np.sum((q - h) * d, 1) / np.maximum(np.sum(d * d, 1), 1e-9), 0, 1)
    return float(np.linalg.norm(q - h - u[:, None] * d, axis=1).min())


def measure(p, yaw, floor, ok):
    c, feet = com(p), p[:, FE.FEET]
    v = np.gradient(c, axis=0) * C.FPS
    k = np.ones(7) / 7
    v = np.stack([np.convolve(v[:, i], k, "same") for i in range(3)], 1)
    sp = FE.hspeed(feet)
    rest = np.percentile(feet[ok][..., 1], 20)
    down = (sp < 25) & (feet[..., 1] < rest + 0.04)
    hv = np.linalg.norm(np.gradient(p[:, 0][:, [0, 2]], axis=0), axis=1) * C.FPS
    out: dict = {"com": [], "xcom": [], "slow": [], "load": [], "sway": []}
    for t in np.flatnonzero(ok & down.any(1))[::4]:
        pts = []
        for i in (0, 1):
            if down[t, i]:
                a, b = F.shoe_line(feet[t, i, 0], feet[t, i, 2], yaw[i][t])
                w = 0.0425 * np.array([np.cos(yaw[i][t]), -np.sin(yaw[i][t])])
                pts += [np.add(a, w), np.subtract(a, w), np.add(b, w), np.subtract(b, w)]
        g = c[t, [0, 2]]
        d = outside(g, np.array(pts)) * 100
        x = g + v[t, [0, 2]] * np.sqrt(max(c[t, 1] - floor, 0.3) / 9.81)
        out["com"].append(d)
        out["xcom"].append(outside(x, np.array(pts)) * 100)
        if hv[t] < 0.3:
            out["slow"].append(d)
        if down[t].all():
            a, b = feet[t, 0][[0, 2]], feet[t, 1][[0, 2]]
            e = b - a
            n = np.linalg.norm(e)
            if n > 0.08:
                out["load"].append(abs(2 * float((g - a) @ e) / n**2 - 1))
                if hv[t] < 0.3:
                    out["sway"].append(abs(float(v[t, [0, 2]] @ e) / n) * 100)
    return out


def job(path):
    from validation.sprint import splits as S
    from validation.sprint.feet_ab import heading

    z = dict(np.load(path))
    gt, x, L, fl = z["gt"].astype(float), z["inputs"].astype(float), z["lengths"], float(z["floor"])
    if len(gt) < 120:
        return None
    root, rot, st = z["root"].astype(float), z["rot"].astype(float), FE.stand_head(z)
    ok = FE.O3.valid_mask(gt) & (gt[:, J["head"], 1] - fl > 0.85 * st)
    if ok.sum() < 60:
        return None
    clip = C.load_clip(S.clip_path(path.stem.replace("__", "/")))
    real = heading(R.canonical_local(clip))
    res = {"person": measure(gt, real, fl, ok)}
    hands, seen = np.stack([x[:, 7:10], x[:, 14:17]], 1), x[:, 22:24] > 0.5
    variants: list[tuple[str, dict]] = [("before", F.BEFORE), ("new", {}), ("calm", F.CALM)]
    for name, cfg in variants:
        r = F.run_clip(
            rot, root, L, z["contact"], fl, st, F.FeetConfig(**cfg), hands, seen, turn=True
        )
        p = R.fk(r, root, L)
        res[name] = measure(p, heading(r), fl, ok)
        if name == "new":  # whose fault: the body over the real feet, the real body over our feet
            a, b = p.copy(), gt.copy()
            legs = [*FE.FEET, J["left_knee"], J["right_knee"]]
            a[:, legs], b[:, legs] = gt[:, legs], p[:, legs]
            res["our body, real feet"] = measure(a, real, fl, ok)
            res["real body, our feet"] = measure(b, heading(r), fl, ok)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--half", type=int)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    fit = json.loads(Path("validation/sprint/cmu_fit.json").read_text())["clips"]
    files = []
    for f in sorted(a.raw.glob("*.npz")):
        d = fit.get(f.stem.replace("__", "/"), {})
        if d.get("fit") in ("typical", "active") and "copy_of" not in d:
            files.append(f)
    if a.half is not None:
        files = files[a.half :: 2]
    with ProcessPoolExecutor(a.workers) as ex:
        res = [r for r in ex.map(job, files) if r]
    print(f"{len(res)} clips")
    for n in res[0]:
        g = {k: np.concatenate([r[n][k] for r in res]) for k in res[0][n]}
        print(
            f"{n:20s} com {np.percentile(g['com'], 50):5.1f} {np.percentile(g['com'], 95):5.1f} | "
            f"xcom {np.percentile(g['xcom'], 50):5.1f} {np.percentile(g['xcom'], 95):5.1f} | "
            f"out {np.mean(g['slow'] > 3) * 100:4.1f} % | load {np.median(g['load']):.2f} "
            f"p90 {np.percentile(g['load'], 90):.2f} | sway {np.median(g['sway']):.1f} "
            f"p90 {np.percentile(g['sway'], 90):.1f}"
        )


if __name__ == "__main__":
    main()

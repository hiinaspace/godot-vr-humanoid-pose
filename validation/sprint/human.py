"""Does the shown body stand, lean and step like a person? Upright frames only.

    uv run python -m validation.sprint.human --raw DIR --kind cmu|real [--half 0|1]
        [--set name:key=value,key=value ...]   (on top of CALM)
    uv run python -m validation.sprint.human --sessions GLOB_OF_RAW_MESSAGES [--feet NAME ...]

width : cm between the ankles, across the hips, standing (hips slow, both feet still)
close : share of that time with the ankles less than 12 cm apart
lean  : % of upright time the head is more than 12 cm outside the line between the ankles,
        episodes per minute, and how long an episode lasts (90 %)
hips  : while the head is 10 cm or more from the middle of the feet, how much of that the hips
        follow (0 = they stay over the feet and the body bends, 1 = the whole body moves over)
small : steps of 3 to 12 cm per minute; all : steps over 12 cm per minute; fix : share of steps
        that are followed by a small step of the same foot within 0.6 s
heel  : times per minute an ankle rises 1.5 cm or more without travelling 3 cm
"""

from __future__ import annotations

import argparse
import glob as globber
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from validation.sprint import conventions as C
from validation.sprint import feet as F
from validation.sprint import feet_eval as FE
from validation.sprint import rest as R

J, FPS = C.J, 60.0


def smooth(x, k=5):
    pad = np.pad(x, [(k // 2, k // 2)] + [(0, 0)] * (x.ndim - 1), "edge")
    c = np.cumsum(np.concatenate([np.zeros_like(pad[:1]), pad]), 0)
    return (c[k:] - c[:-k]) / k


def moves(f, v, up):
    """[(start, end, distance, rise)] of every stretch in which a foot is not at rest."""
    m = (v > 0.12) | (np.abs(np.gradient(f[:, 1])) * FPS > 0.10)
    out = []
    for a, b in FE.runs(m):
        if b - a >= 3 and a > 0 and b < len(f) and up[a:b].all():
            d = float(np.hypot(*(f[b] - f[a - 1])[[0, 2]]))
            out.append((a, b, d, float(np.ptp(f[a - 1 : b + 1, 1]))))
    return out


def across(p):
    """[T,2] unit vector to the body's left, from the shoulders."""
    side = smooth(p[:, J["left_shoulder"]] - p[:, J["right_shoulder"]])[:, [0, 2]]
    return side / np.maximum(np.linalg.norm(side, axis=1), 1e-6)[:, None]


def measure(p, up, side=None):
    """p [T,14,3] metres at 60 Hz; up [T] bool. Raw numbers, pooled over clips by ``pool``."""
    side = across(p) if side is None else side
    p = smooth(p)
    feet, hips, head = p[:, FE.FEET], p[:, J["hips"]], p[:, J["head"]]
    v = np.linalg.norm(np.gradient(feet[:, :, [0, 2]], axis=0), axis=-1) * FPS
    hv = np.linalg.norm(np.gradient(hips[:, [0, 2]], axis=0), axis=-1) * FPS
    gap = (feet[:, 0] - feet[:, 1])[:, [0, 2]]
    quiet = up & (hv < 0.2) & (v < 0.1).all(1)
    out = {"min": up.sum() / FPS / 60, "width": np.sum(gap * side, 1)[quiet][::6] * 100}
    a, b, h = feet[:, 0][:, [0, 2]], feet[:, 1][:, [0, 2]], head[:, [0, 2]]
    ab = b - a
    u = np.clip(np.sum((h - a) * ab, 1) / np.maximum(np.sum(ab * ab, 1), 1e-9), 0, 1)
    off = np.linalg.norm(h - a - u[:, None] * ab, axis=1)
    slow = up & (hv < 0.5)
    ep = [(y - x) / FPS for x, y in FE.runs((off > 0.12) & up) if y - x >= 6]
    out |= {"lean_t": ((off > 0.12) & up).sum(), "up": up.sum(), "lean": np.array(ep)}
    d = h - 0.5 * (a + b)
    n = np.linalg.norm(d, axis=1)
    sel = slow & (n > 0.10)
    e = d / np.maximum(n, 1e-6)[:, None]
    along = np.sum((hips[:, [0, 2]] - 0.5 * (a + b)) * e, 1)
    out["hips"] = (along / np.maximum(n, 1e-6))[sel][::6]
    lat = np.abs(np.sum(e * side, 1)) > 0.8
    out["hips_side"] = (along / np.maximum(n, 1e-6))[sel & lat][::6]
    small = big = fix = heel = 0
    for k in (0, 1):
        mv = moves(feet[:, k], v[:, k], up)
        for i, (_, e1, dist, rise) in enumerate(mv):
            big += dist >= 0.12
            small += 0.03 <= dist < 0.12
            heel += dist < 0.03 and rise >= 0.015
            if dist >= 0.12 and i + 1 < len(mv):
                nx = mv[i + 1]
                fix += nx[0] - e1 < 36 and 0.03 <= nx[2] < 0.12
    return out | {"small": small, "big": big, "fix": fix, "heel": heel}


def pool(ms):
    out = {}
    for k in ms[0]:
        v = [m[k] for m in ms]
        out[k] = np.concatenate(v) if isinstance(v[0], np.ndarray) else sum(v)
    return out


def rates(g):
    m, up = max(g["min"], 1e-6), max(g["up"], 1)
    pc = lambda x, q: float(np.percentile(x, q)) if len(x) else np.nan  # noqa: E731
    return {
        "width": pc(g["width"], 50),
        "close": float(np.mean(g["width"] < 12)) * 100 if len(g["width"]) else np.nan,
        "lean%": g["lean_t"] / up * 100,
        "lean/min": len(g["lean"]) / m,
        "lean s90": pc(g["lean"], 90),
        "hips": pc(g["hips"], 50),
        "hips side": pc(g["hips_side"], 50),
        "small": g["small"] / m,
        "steps": g["big"] / m,
        "fix%": g["fix"] / max(g["big"], 1) * 100,
        "heel": g["heel"] / m,
    }


def show(name, groups):
    """groups: one list of clip measures per person; every person counts the same."""
    q = [rates(pool(ms)) for ms in groups]
    mins = sum(m["min"] for ms in groups for m in ms)
    txt = "  ".join(f"{k} {np.nanmedian([x[k] for x in q]):6.2f}" for k in q[0])
    print(f"{name:14s} {mins:5.1f} min {len(q):2d} people | {txt}")


def job(a):
    path, sets = a
    z = dict(np.load(path))
    gt, x, L = z["gt"].astype(float), z["inputs"].astype(float), z["lengths"]
    rot, root, fl, st = z["rot"].astype(float), z["root"].astype(float), float(z["floor"]), 0.0
    st = FE.stand_head(z)
    up = gt[:, J["head"], 1] - fl > 0.85 * st
    if len(gt) < 120 or up.sum() < 60:
        return None
    up &= FE.O3.valid_mask(gt)
    net = R.fk(rot, root, L)
    seen_arms = np.isfinite(gt[:, J["left_shoulder"]]).all()
    side = None if seen_arms else across(net)  # S's own takes have no shoulder trackers
    out = {"person": measure(gt, up, side), "network": measure(net, up)}
    hands, seen = np.stack([x[:, 7:10], x[:, 14:17]], 1), x[:, 22:24] > 0.5
    for name, cfg in sets.items():
        r = F.run_clip(rot, root, L, z["contact"], fl, st, F.FeetConfig(**cfg), hands, seen)
        out[name] = measure(R.fk(r, root, L), up)
    return out


def session(a):
    """What the mirror drew in a recorded session, replayed with the given feet."""
    path, model, feet = a
    import os

    os.environ["VRHP_FEET"] = feet if feet in F.LIVE else ""
    if feet not in F.LIVE:  # key=value,... on top of CALM
        F.LIVE[""] = F.CALM | {k: json.loads(v) for k, v in (q.split("=") for q in feet.split(","))}
    from validation.sprint.mirror_replay import _Keep
    from validation.vr_pose_validation import live_capture as LC
    from validation.vr_pose_validation.learned_estimator import LearnedEstimator

    est = LearnedEstimator(model_path=model, stats_every=0)
    keep, rows = _Keep(est), []
    for line in open(path):
        m = json.loads(line)
        if m.get("type") == "reset_estimator":
            est.reset()
        if "sample" not in m:
            continue
        LC._estimate_frame_from_message(m, keep)  # ty:ignore[invalid-argument-type]
        j = keep.last.joints
        up = est.rt.body.ctl.body == F.STAND
        pos = [x for n in C.JOINTS for x in j[n].transform.position]
        rows.append([keep.last.timestamp_seconds, up, *pos])
    x = np.array(rows)
    g = np.arange(x[0, 0], x[-1, 0], 1 / FPS)
    y = np.stack([np.interp(g, x[:, 0], x[:, i]) for i in range(1, x.shape[1])], 1)
    p, up = y[:, 1:].reshape(len(g), -1, 3), y[:, 0] > 0.99
    low = p[:, J["head"], 1] < 0.85 * np.percentile(p[:, J["head"], 1], 95)
    return measure(p, up & ~low)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--raw", type=Path)
    ap.add_argument("--kind", choices=("cmu", "real"), default="cmu")
    ap.add_argument("--half", type=int)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--sessions")
    ap.add_argument("--feet", nargs="*", default=["before", "", "wide"])
    ap.add_argument("--model", default=".cache/runtime/live.onnx")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    if a.sessions:
        paths = sorted(globber.glob(a.sessions))
        jobs = [(p, a.model, f) for f in a.feet for p in paths]
        with ProcessPoolExecutor(a.workers) as ex:
            res = list(ex.map(session, jobs))
        for i, f in enumerate(a.feet):
            show(f"mirror {f or 'default'}", [res[i * len(paths) : (i + 1) * len(paths)]])
        return
    files = sorted(a.raw.glob("*.npz"))
    if a.kind == "cmu":
        fit = json.loads(Path("validation/sprint/cmu_fit.json").read_text())["clips"]
        d = {f: fit.get(f.stem.replace("__", "/"), {}) for f in files}
        files = [f for f in files if d[f].get("fit") in ("typical", "active")]
        files = [f for f in files if "copy_of" not in d[f]]
    if a.half is not None:
        files = files[a.half :: 2]
    sets: dict = {"quick": dict(F.QUICK), "calm": dict(F.CALM)}
    for s in a.set:
        n, kv = s.split(":", 1)
        sets[n] = dict(F.CALM) | {
            k: json.loads(v) for k, v in (q.split("=") for q in kv.split(","))
        }
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(job, [(f, sets) for f in files], chunksize=2))
    who: dict = {}
    for f, r in zip(files, res, strict=True):
        if r:
            who.setdefault(f.stem.split("__")[1] if a.kind == "cmu" else "S", []).append(r)
    who = {k: v for k, v in who.items() if sum(r["person"]["min"] for r in v) > 0.3}
    for n in next(iter(who.values()))[0]:
        show(n, [[r[n] for r in v] for v in who.values()])


if __name__ == "__main__":
    main()

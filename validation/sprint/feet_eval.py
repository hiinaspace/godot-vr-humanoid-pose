"""Foot metrics that track what a viewer sees, on cached raw predictions (cache_raw.py).

    uv run python -m validation.sprint.feet_eval --raw DIR --sets cmu_val xsens_val

Columns (GT gets its own row; "good" is close to GT, not zero):
  glide     metres per minute the displayed feet travel sideways faster than 20 cm/s while within
            2 cm of their resting height (until Round 5: of the floor) in two adjacent frames.
            Needs no GT: also works on live captures.
  slide50/95  cm a displayed foot moves during one GT stance (>= 0.2 s).
  steps     predicted / GT step count; stepF1 steps matched within 0.2 s; len = step length ratio.
  still     cm/s foot speed while GT feet and hips are still.
  hover95   cm above the floor during GT stance.
  foot/lower  cm mean error of feet / of hips, knees, feet.
  knee      knee pops per minute (> 20 deg in a frame where GT moves < 5 deg).
  swing     false swings per minute: a shown foot ends up > 20 cm away within 0.5 s although the
            real foot stays within 10 cm for 1.5 s around it. Unlike slide it forgives a late step.
  follow    share of real foot moves (> 15 cm in 0.5 s) in which the shown foot moves > 7.5 cm.
            Read it next to swing: a frozen foot has no false swings.
  lean50/90  cm from the point below the head to the line between the ankles: how far the body hangs
            outside its feet. Compare with the real row; a body that steps in time matches it.
  prelean   the same, median at the moment a shown step starts.
  late      s, median start of a shown step after the real one it answers (same foot, -0.3..+1 s).
  missed / extra   share of real steps nobody answers / of shown steps that answer none.
  land      cm between the shown and the real landing point of matched steps, median.
  hang      s per minute a foot stays (>= 0.3 s, < 10 cm/s) more than 3 cm above its resting height.
Slices come from the tracked head: walk, crouchwalk, still, low, rise.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from validation.sprint import conventions as C
from validation.sprint import feet as F
from validation.sprint import oracle_v2 as O2
from validation.sprint import oracle_v3 as O3
from validation.sprint import post as P
from validation.sprint import rest as R

FEET, FPS = O2.FEET, C.FPS
LOWER = [C.J[n] for n in ("hips", "left_knee", "right_knee", "left_foot", "right_foot")]
SLICES = ("all", "walk", "crouchwalk", "still", "low", "rise")


def stand_head(z) -> float:
    """Standing head-joint height from calibration (never read from the clip)."""
    return float(z["height"])


def runs(b):
    d = np.diff(np.concatenate([[0], b.astype(int), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0], strict=True))


def hspeed(p):
    """[T,2] cm/s central difference, ends repeated."""
    v = np.linalg.norm(p[2:, :, [0, 2]] - p[:-2, :, [0, 2]], axis=-1) * FPS / 2 * 100
    return np.concatenate([v[:1], v, v[-1:]])


def steps(p):
    """Step events per foot: horizontal speed crosses 40 cm/s up, ends below 20; travel >= 8 cm."""
    v, out = hspeed(p), []
    for k in (0, 1):
        on, ev, s = False, [], 0
        for t, x in enumerate(v[:, k]):
            if not on and x > 40:
                on, s = True, t
            elif on and x < 20:
                on = False
                d = np.linalg.norm(p[t, k, [0, 2]] - p[s, k, [0, 2]])
                if t - s >= 5 and d >= 0.08:
                    ev.append(((s + t) / 2, d))
        out.append(ev)
    return out


def false_swings(pf, gf):
    """[T] number of feet that start a swing the real foot does not make (within +-0.5 s)."""
    n, w, out = len(pf), int(FPS / 2), np.zeros(len(pf))
    for k in (0, 1):
        p, g = pf[:, k][:, [0, 2]], gf[:, k][:, [0, 2]]
        t = 0
        while t < n - w:
            if np.linalg.norm(p[t + w] - p[t]) > 0.20:
                q = g[max(0, t - w) : t + 2 * w]
                if np.ptp(q, axis=0).max() < 0.10:
                    out[t] += 1
                    t += w
            t += 1
    return out


def follow(pf, gf):
    """[T, 2] moves: the real foot travels > 15 cm in 0.5 s; hits: the shown one > 7.5 cm then.
    A foot that never moves scores 0 here, which false_swings cannot see."""
    w = int(FPS / 2)
    moves, hits = np.zeros((2, len(pf), 2), bool)
    if len(pf) > w:
        d = [np.linalg.norm((x[w:] - x[:-w])[..., [0, 2]], axis=-1) for x in (gf, pf)]
        moves[w // 2 : w // 2 + len(d[0])] = d[0] > 0.15
        hits[w // 2 : w // 2 + len(d[0])] = (d[0] > 0.15) & (d[1] > 0.075)
    return moves, hits


def lean(feet, head):
    """[T] metres from the head's ground point to the segment between the two ankles."""
    a, b, h = feet[:, 0][:, [0, 2]], feet[:, 1][:, [0, 2]], head[:, [0, 2]]
    d = b - a
    u = np.sum((h - a) * d, -1) / np.maximum(np.sum(d * d, -1), 1e-9)
    return np.linalg.norm(h - a - np.clip(u, 0.0, 1.0)[:, None] * d, axis=-1)


def step_spans(p):
    """Like ``steps`` but (first frame, last frame) of every step, per foot."""
    v, out = hspeed(p), []
    for k in (0, 1):
        on, ev, s = False, [], 0
        for t, x in enumerate(v[:, k]):
            if not on and x > 40:
                on, s = True, t
            elif on and x < 20:
                on = False
                if t - s >= 5 and np.linalg.norm(p[t, k, [0, 2]] - p[s, k, [0, 2]]) >= 0.08:
                    ev.append((s, t))
        out.append(ev)
    return out


def answer_steps(shown, real):
    """Pair each real step with the closest-in-time shown step of the same foot that starts between
    0.3 s before and 1 s after it. Returns [(real span, shown span)], per foot."""
    out = []
    for a, b in zip(shown, real, strict=True):
        pairs = sorted(
            (abs(x[0] - g[0]), i, j)
            for i, x in enumerate(a)
            for j, g in enumerate(b)
            if -0.3 * FPS <= x[0] - g[0] <= FPS
        )
        ua, ub, m = set(), set(), []
        for _, i, j in pairs:
            if i not in ua and j not in ub:
                ua.add(i)
                ub.add(j)
                m.append((b[j], a[i]))
        out.append(m)
    return out


def rest_height(feet, up):
    """Ankle height above the floor of a foot that stands: per clip, from the real feet."""
    y = feet[..., 1][up[:, None] & (hspeed(feet) < 10)]
    return float(np.percentile(y, 25)) if y.size > 30 else None


def hanging(feet, rest):
    """[T] number of feet that stay in the air: slow for 0.3 s and > 3 cm above resting height."""
    out = np.zeros(len(feet))
    b = (feet[..., 1] > rest + 0.03) & (hspeed(feet) < 10)
    for k in (0, 1):
        for s, e in runs(b[:, k]):
            if e - s >= 0.3 * FPS:
                out[s:e] += 1
    return out


def step_faults(feet, head, real, sel, rest):
    """The three faults S saw in the mirror (2026-12-24), as sums for ``evaluate``."""
    ld = lean(feet, head) * 100
    a, b = step_spans(feet), step_spans(real)
    late, land, n_real, n_shown = [], [], 0, 0
    for k, m in enumerate(answer_steps(a, b)):
        n_real += sum(bool(sel[g[0]]) for g in b[k])
        n_shown += sum(bool(sel[x[0]]) for x in a[k])
        for g, x in m:
            if sel[g[0]]:
                late.append((x[0] - g[0]) / FPS)
                land.append(100 * np.linalg.norm((feet[x[1], k] - real[g[1], k])[[0, 2]]))
    return {
        "lean": ld[sel][:: max(1, int(sel.sum()) // 3000)].tolist(),
        "prelean": [float(ld[x[0]]) for q in a for x in q if sel[x[0]]],
        "late": late,
        "land": [float(x) for x in land],
        "n_real": n_real,
        "n_shown": n_shown,
        "hang": float(hanging(feet, rest)[sel].sum() / FPS) if rest is not None else 0.0,
        "hang_n": int(sel.sum()) if rest is not None else 0,
    }


def slices(gt, floor, stand, ok):
    h = (gt[:, C.J["head"], 1] - floor) / stand
    k = int(FPS)
    kern = np.ones(k) / k
    hv = np.zeros(len(gt))
    hv[1:] = np.linalg.norm(np.diff(gt[:, 0][:, [0, 2]], axis=0), axis=-1) * FPS
    hv = np.convolve(hv, kern, "same")
    vy = np.convolve(np.gradient(h), kern, "same") * FPS
    return {
        "all": ok,
        "walk": ok & (hv > 0.4) & (h > 0.85),
        "crouchwalk": ok & (hv > 0.25) & (h > 0.5) & (h <= 0.85),
        "still": ok & (hv < 0.1) & (h > 0.85),
        "low": ok & (h <= 0.6),
        "rise": ok & (vy > 0.15),
    }


def measure(pos, gt, floor, stand, rest=None):
    part = ~np.isfinite(gt).all((0, 2))  # joints nobody tracked (real headset recordings)
    if part.any():
        gt = np.where(part[None, :, None], pos, gt)
    ok = np.ones(len(gt), bool) if part.any() else O3.valid_mask(gt)
    pf, gf = pos[:, FEET], gt[:, FEET]
    up = ok & (gt[:, C.J["head"], 1] - floor > 0.85 * stand)
    own = rest_height(pf, up)
    if rest is None:
        # The shown feet may rest higher than the real ones (another ankle), never count as lower.
        found = [h for h in (rest_height(gf, up), own) if h is not None]
        rest = max(found) if found else None
    v, gv = hspeed(pf), hspeed(gf)
    low = pf[..., 1] < max(floor, own if own is not None else floor) + 0.02
    low[1:] &= low[:-1]
    glide = np.where(low & (v > 20), v / 100 / FPS, 0).sum(1)
    contact = (gf[..., 1] < floor + O2.CONTACT_H) & (gv < O2.CONTACT_V * 100)
    hips_v = np.linalg.norm(np.gradient(gt[:, 0], axis=0), axis=-1) * FPS * 100
    quiet = (gv.max(1) < 5) & (hips_v < 10)
    err = np.linalg.norm(pos - gt, axis=-1) * 100
    lp = R.swing_from_positions(pos)[:, O2.POP_JOINTS[4:]]
    lg = R.swing_from_positions(gt)[:, O2.POP_JOINTS[4:]]
    pop = np.zeros(len(pos))
    pop[1:] = (
        (C.qgeodesic_deg(lp[1:], lp[:-1]) > O2.POP_PRED_DEG)
        & (C.qgeodesic_deg(lg[1:], lg[:-1]) < O2.POP_GT_DEG)
    ).any(1)
    ps, gs = steps(pf), steps(gf)
    fs = false_swings(pf, gf)
    moves, hits = follow(pf, gf)
    out = {}
    for name, sel in slices(gt, floor, stand, ok).items():
        if not sel.any():
            continue
        m: dict = {
            "n": int(sel.sum()),
            "glide": float(glide[sel].sum()),
            "pop": float(pop[sel].sum()),
            "swing": float(fs[sel].sum()),
            "moves": int(moves[sel].sum()),
            "follows": int(hits[sel].sum()),
        }
        m["foot"], m["lower"] = (
            float(err[sel][:, FEET].mean(1).sum()),
            float(err[sel][:, LOWER].mean(1).sum()),
        )
        m["full"] = float(err[sel][:, C.NONINPUT_IDX].mean(1).sum())
        q = sel & quiet
        m["still_n"], m["still"] = int(q.sum()), float(v[q].mean(1).sum())
        sl, hov = [], []
        for k in (0, 1):
            for a, b in runs(contact[:, k] & sel):
                if b - a >= 12:
                    q0 = pf[a:b, k][:, [0, 2]]
                    sl.append(float(np.linalg.norm(q0 - q0[0], axis=-1).max() * 100))
            c = contact[:, k] & sel
            hov += ((pf[c, k, 1] - floor) * 100).tolist()
        m["slide"], m["hover"] = sl, hov[:: max(1, len(hov) // 2000)]
        np_, ng, hit, lens, leng = 0, 0, 0, 0.0, 0.0
        for k in (0, 1):
            a = [e for e in ps[k] if sel[int(e[0])]]
            b = [e for e in gs[k] if sel[int(e[0])]]
            np_, ng = np_ + len(a), ng + len(b)
            lens, leng = lens + sum(e[1] for e in a), leng + sum(e[1] for e in b)
            used = set()
            for e in a:
                c = [(abs(e[0] - g[0]), i) for i, g in enumerate(b) if i not in used]
                if c and min(c)[0] <= 0.2 * FPS:
                    used.add(min(c)[1])
                    hit += 1
        m.update(sp=np_, sg=ng, hit=hit, lp=lens, lg=leng)
        m.update(step_faults(pf, pos[:, C.J["head"]], gf, sel, rest))
        out[name] = m
    return out


def predict(z, method, cfg):
    rot, root, L = z["rot"].astype(float), z["root"].astype(float), z["lengths"]
    fl = float(z["floor"])
    if method == "gt":
        return z["gt"].astype(float)
    if method == "raw":
        return R.fk(rot, root, L)
    if method == "clamp":
        return R.fk(P.floor_clamp(rot, root, L, fl), root, L)
    if method == "lock":  # what won the November blind A/B
        r = P.foot_lock(rot, root, L, z["contact"], thr=0.35, max_drift=0.20)
        r = P.floor_clamp(r, root, L, fl)
        x = z["inputs"].astype(float)
        r = P.hand_postfix(r, root, L, np.stack([x[:, 7:10], x[:, 14:17]], 1), x[:, 22:24] > 0.5)
        return R.fk(r, root, L)
    if method == "ctl":
        x = z["inputs"].astype(float)
        hands, ok = np.stack([x[:, 7:10], x[:, 14:17]], 1), x[:, 22:24] > 0.5
        r = F.run_clip(
            rot, root, L, z["contact"], fl, stand_head(z), F.FeetConfig(**cfg), hands, ok
        )
        return R.fk(r, root, L)
    raise ValueError(method)


def _job(a):
    path, methods = a
    z = dict(np.load(path))
    gt = z["gt"].astype(float)
    return {
        lab: measure(predict(z, m, cfg), gt, float(z["floor"]), stand_head(z))
        for lab, m, cfg in methods
    }


def pct(ms, key, q) -> float:
    x = np.concatenate([m[key] for m in ms])
    return float(np.percentile(x, q)) if x.size else np.nan


def evaluate(raw: Path, sets, methods, workers=8, every=1, only=None):
    files = [f for s in sets for f in sorted((raw / s).glob("*.npz"))][::every]
    if only:
        files = [f for f in files if any(o in f.name for o in only)]
    files.sort(key=lambda f: -f.stat().st_size)
    acc: dict = defaultdict(lambda: defaultdict(list))
    with ProcessPoolExecutor(workers) as ex:
        for r in ex.map(_job, [(f, methods) for f in files], chunksize=1):
            for lab, d in r.items():
                for s, m in d.items():
                    acc[lab][s].append(m)
    out: dict = {}
    for lab, d in acc.items():
        out[lab] = {}
        for s, ms in d.items():
            t = lambda k: sum(m[k] for m in ms)  # noqa: B023, E731
            n = t("n")
            sl = np.concatenate([m["slide"] for m in ms] + [np.zeros(0)])
            hv = np.concatenate([m["hover"] for m in ms] + [np.zeros(0)])
            out[lab][s] = {
                "min": n / FPS / 60,
                "glide": t("glide") / (n / FPS / 60),
                "slide50": float(np.median(sl)) if sl.size else np.nan,
                "slide95": float(np.percentile(sl, 95)) if sl.size else np.nan,
                "steps": t("sp") / max(t("sg"), 1),
                "stepF1": 2 * t("hit") / max(t("sp") + t("sg"), 1),
                "len": (t("lp") / max(t("sp"), 1)) / max(t("lg") / max(t("sg"), 1), 1e-9),
                "still": t("still") / max(t("still_n"), 1),
                "hover95": float(np.percentile(hv, 95)) if hv.size else np.nan,
                "foot": t("foot") / n,
                "lower": t("lower") / n,
                "full": t("full") / n,
                "knee": t("pop") / (n / FPS / 60),
                "swing": t("swing") / (n / FPS / 60),
                "follow": t("follows") / t("moves") if t("moves") else np.nan,
                "lean50": pct(ms, "lean", 50),
                "lean90": pct(ms, "lean", 90),
                "prelean": pct(ms, "prelean", 50),
                "late": pct(ms, "late", 50),
                "missed": 1 - sum(len(m["late"]) for m in ms) / max(t("n_real"), 1),
                "extra": 1 - sum(len(m["late"]) for m in ms) / max(t("n_shown"), 1),
                "land": pct(ms, "land", 50),
                "hang": t("hang") / max(t("hang_n") / FPS / 60, 1e-9),
            }
    return out


def table(res) -> str:
    cols = list(next(iter(next(iter(res.values())).values())))
    L = []
    for s in SLICES:
        L += [f"\n{s:11s}" + "".join(f"{c:>9s}" for c in cols)]
        for lab, d in res.items():
            if s in d:
                L.append(f"{lab:11s}" + "".join(f"{d[s][c]:9.2f}" for c in cols))
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--sets", nargs="+", default=["cmu_val", "xsens_val"])
    ap.add_argument("--methods", nargs="+", default=["gt", "raw", "clamp", "lock", "ctl"])
    ap.add_argument("--set", nargs="*", default=[], help="FeetConfig overrides key=value for ctl")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)
    cfg = {k: float(v) for k, v in (s.split("=") for s in a.set)}
    dataclasses.replace(F.FeetConfig(), **cfg)
    res = evaluate(a.raw, a.sets, [(m, m, cfg) for m in a.methods], a.workers, a.every, a.only)
    print(table(res))
    if a.json:
        a.json.write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

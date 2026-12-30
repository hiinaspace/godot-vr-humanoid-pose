"""Compare foot-controller settings on cached network output.

    uv run python -m validation.sprint.feet_ab --raw DIR --kind cmu|real [--half 0|1] [--every N]
        [--set name:key=value,key=value ...]

``before`` is the controller until Round 10, ``new`` the defaults, ``calm`` with slower steps.
cmu: typical and active clips only.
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
from validation.sprint.mirror_replay import overlap, runs, steps

RATES = ("swing", "pop", "glide")


def heading(rot):
    g = C.global_rotations(rot)
    f = [C.qrotate(g[:, j], np.array(F.FWD)) for j in FE.FEET]
    return [np.arctan2(x[:, 0], x[:, 2]) for x in f]


def job(a):
    path, sets = a
    z = dict(np.load(path))
    gt, x, L = z["gt"].astype(float), z["inputs"].astype(float), z["lengths"]
    if len(gt) < 60:
        return None
    out = {}
    for name, cfg in sets.items():
        tr: list = []
        r = F.run_clip(
            z["rot"].astype(float),
            z["root"].astype(float),
            L,
            z["contact"],
            float(z["floor"]),
            FE.stand_head(z),
            F.FeetConfig(**cfg),
            np.stack([x[:, 7:10], x[:, 14:17]], 1),
            x[:, 22:24] > 0.5,
            trace=tr,
            turn=True,
        )
        p, t = R.fk(r, z["root"].astype(float), L), np.array(tr)
        m = FE.measure(p, gt, float(z["floor"]), FE.stand_head(z))
        ok, up = FE.O3.valid_mask(gt), t[:, 0] == F.STAND
        feet, yaw = [p[:, k] for k in FE.FEET], heading(r)
        ov = overlap(feet, yaw) & up
        turn = [
            float(np.degrees(np.ptp(np.unwrap(yaw[k][a:b]))))
            for k in (0, 1)
            for a, b in runs((t[:, 1 + k] == F.PLANTED) & up)
            if b - a > 18
        ]
        e = 100 * np.linalg.norm(p - gt, axis=-1)[ok][:, FE.FEET].mean(-1)
        out[name] = dict(
            all=m.get("all"),
            walk=m.get("walk"),
            touch=int(ov.sum()),
            touches=len(runs(ov)),
            up=int(up.sum()),
            turn=turn,
            steps=[s for f in feet for s in steps(f)],
            err=float(np.nansum(e)),
            n=int(ok.sum()),
        )
    return out


def line(name, rs):
    t = lambda k: sum(r[k] for r in rs)  # noqa: E731
    al, w = [r["all"] for r in rs if r["all"]], [r["walk"] for r in rs if r["walk"]]
    q = lambda ms, k: sum(m[k] for m in ms)  # noqa: E731
    s = np.array([x for r in rs for x in r["steps"]]).reshape(-1, 2)
    T = [s[(s[:, 0] >= a) & (s[:, 0] < b), 1] for a, b in ((0.15, 0.35), (0.35, 0.70))]
    turn, mins = [x for r in rs for x in r["turn"]], q(al, "n") / 3600
    land = f"{FE.pct(w, 'land', 50):5.1f}" if w else "    -"
    err = t("err") / t("n")
    late = f"{FE.pct(w, 'late', 50):.2f}" if w else "-"
    matched = sum(len(m["late"]) for m in w) / max(q(w, "n_real"), 1)
    touch, touches = 100 * t("touch") / t("up"), t("touches") / t("up") * 3600
    ratio, rate = q(al, "sp") / max(q(al, "sg"), 1), {k: q(al, k) / mins for k in RATES}
    return (
        f"{name:7s} step time {np.median(T[0]):.2f} / {np.median(T[1]):.2f} s, touch {touch:4.1f}% "
        f"{touches:4.1f}/min, planted turn {np.median(turn):4.1f} deg | walk: land {land} "
        f"matched {matched:.3f} late {late} | steps {ratio:.2f} feet {err:5.2f} cm, "
        f"per min: false swings {rate['swing']:4.2f}, knee pops {rate['pop']:4.2f}, "
        f"glide {rate['glide']:.2f} | {mins:.0f} min"
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--kind", choices=("cmu", "real"), required=True)
    ap.add_argument("--half", type=int)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    files = sorted(a.raw.glob("*.npz"))
    if a.kind == "cmu":
        fit = json.loads(Path("validation/sprint/cmu_fit.json").read_text())["clips"]
        info = lambda f: fit.get(f.stem.replace("__", "/"), {})  # noqa: E731
        files = [
            f
            for f in files
            if info(f).get("fit") in ("typical", "active") and "copy_of" not in info(f)
        ]
    if a.half is not None:
        files = files[a.half :: 2]
    files = files[:: a.every]
    sets: dict = {"before": F.BEFORE, "new": {}, "calm": F.CALM}
    for s in a.set:
        n, kv = s.split(":", 1)
        sets[n] = {k: float(v) for k, v in (x.split("=") for x in kv.split(",") if x)}
    with ProcessPoolExecutor(a.workers) as ex:
        res = [r for r in ex.map(job, [(f, sets) for f in files]) if r]
    print(f"{a.kind}, {len(res)} clips")
    for n in sets:
        print(line(n, [r[n] for r in res]))


if __name__ == "__main__":
    main()

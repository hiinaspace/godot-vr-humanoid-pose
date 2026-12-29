"""Score networks trained with and without --step-loss (ROUNDS.md Round 7).

    uv run python -m validation.sprint.plan_eval --run r7_p0 --out FILE [--half 0|1] [--grid]

Uses last.pt, never best.pt: best.pt is picked on validation clips. Those clips (every 6th of the
val table) are left out here as well. ``ahead`` is the error of the predicted landing point itself,
by how long before the landing it was asked, next to where the network says the foot is then.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from validation.sprint import conventions as C
from validation.sprint import cost_curve as CC
from validation.sprint import feet as F
from validation.sprint import feet_eval as FE
from validation.sprint import rest as R
from validation.sprint import step_oracle as SO

AHEAD = (0.5, 0.4, 0.3, 0.2, 0.1, 0.0)
# name -> (probability that counts as a step, use the time, lift lead in s), or None = no plan
WAYS = {
    "own": None,
    "where": (0.5, False, 0.0),
    "where+when": (0.5, True, 0.0),
    "when-0.1": (0.5, True, 0.1),
    "sure": (0.7, True, 0.0),
}


def to_plan(pr, way):
    thr, time, lead = way
    out = []
    for t in range(len(pr)):
        row = []
        for p, x, z, s in pr[t].tolist():
            if time:
                row.append((x, z, max(s - lead, 0.0) if p > thr else SO.STAY))
            else:
                row.append((x, z, None) if p > thr else (None, None, None))
        out.append(row)
    return out


def job(a):
    path, ckpt, ways = a
    import torch

    from validation.sprint import train

    torch.set_num_threads(1)
    z = dict(np.load(path))
    gt, floor, stand = z["gt"].astype(float), float(z["floor"]), FE.stand_head(z)
    if len(gt) < 60:
        return None
    model = train.ModelPredictor.load(ckpt, dev="cpu")
    x = z["inputs"].astype(np.float32)
    pred = model.predict_clip_meta(x, CC.calib_of(z), {"dataset": "cmu"})
    rot, root = pred.rotations.astype(float), pred.root_pos.astype(float)
    hands, ok = np.stack([x[:, 7:10], x[:, 14:17]], 1).astype(float), x[:, 22:24] > 0.5
    args = (z["lengths"], model.last_contact, floor, stand, None, hands, ok)
    sel = FE.slices(gt, floor, stand, FE.O3.valid_mask(gt))["walk"]
    g = gt[:, FE.FEET]
    raw = R.fk(rot, root, z["lengths"])[:, FE.FEET]
    ahead = []
    for k, spans in enumerate(FE.step_spans(g)):
        for s, e in spans:
            if sel[s]:
                row = []
                for d in AHEAD:
                    t = e - round(d * C.FPS)
                    if t < 0:
                        row += [np.nan] * 4
                        continue
                    row.append(100 * np.linalg.norm((raw[t, k] - g[e, k])[[0, 2]]))
                    if model.last_plan is None:
                        row += [np.nan] * 3
                        continue
                    p, px, pz, sec = model.last_plan[t, k]
                    row += [100 * np.hypot(px - g[e, k, 0], pz - g[e, k, 2]), abs(sec - d), p]
                ahead.append(row)
    out = {}
    for name, way in ways.items():
        if way is not None and model.last_plan is None:
            continue
        plan = None if way is None else to_plan(model.last_plan, way)
        pos = R.fk(F.run_clip(rot, root, *args, plan=plan), root, z["lengths"])
        m = FE.measure(pos, gt, floor, stand)
        spans = FE.answer_steps(FE.step_spans(pos[:, FE.FEET]), FE.step_spans(g))
        lands = {
            f"{Path(path).stem}:{k}:{r[0]}": float(
                100 * np.linalg.norm((pos[y[1], FE.FEET[k]] - g[r[1], k])[[0, 2]])
            )
            for k, q in enumerate(spans)
            for r, y in q
            if sel[r[0]]
        }
        up = 100 * np.linalg.norm((pos - gt)[:, C.UPPER_IDX], axis=-1).mean(-1)
        whole = 100 * np.linalg.norm(pos - gt, axis=-1).mean(-1)
        v = FE.O3.valid_mask(gt)
        out[name] = (m, lands, float(up[v].sum()), float(whole[v].sum()))
    return out, ahead


COLS = "land matched stepF1 steps prelean swing/m foot body upper".split()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--raw", type=Path, default=Path(".cache/feet/flag/cmu/cmu_val"))
    ap.add_argument("--half", type=int, help="0: tune on it, 1: report on it")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from validation.sprint import train as T

    ids = list(np.load(T.DATA / "val_table.npz")["ids"])
    picked = {i.replace("/", "__") for i in ids[::6]}
    files = [f for f in sorted(a.raw.glob("*.npz")) if f.stem not in picked]
    if a.half is not None:
        files = files[a.half :: 2]
    print(len(files), "clips")
    res = json.loads(a.out.read_text()) if a.out.exists() else {}
    print(f"{'':20s}" + "".join(f"{c:>9s}" for c in COLS))
    for run in a.runs:
        ck = T.RUNS / run / "last.pt"
        with ProcessPoolExecutor(a.workers) as ex:
            got = [r for r in ex.map(job, [(f, ck, WAYS) for f in files], chunksize=4) if r]
        ah = np.array([row for _, q in got for row in q]).reshape(-1, len(AHEAD), 4)
        print(run, "seconds before landing", AHEAD)
        for i, what in enumerate(("foot now cm", "landing cm", "time err s", "p")):
            med = np.nanmedian(ah[..., i], 0) if np.isfinite(ah[..., i]).any() else []
            print(f"   {what:12s}", np.round(med, 2))
        for name in WAYS:
            v = [o[name] for o, _ in got if name in o]
            if not v:
                continue
            w = [m["walk"] for m, *_ in v if "walk" in m]
            al = [m["all"] for m, *_ in v if "all" in m]
            t = lambda ms, k: sum(m[k] for m in ms)  # noqa: E731
            n = t(al, "n")
            row = [
                FE.pct(w, "land", 50),
                sum(len(m["late"]) for m in w) / t(w, "n_real"),
                2 * t(w, "hit") / (t(w, "sp") + t(w, "sg")),
                t(w, "sp") / t(w, "sg"),
                FE.pct(w, "prelean", 50),
                t(al, "swing") / (n / C.FPS / 60),
                t(w, "foot") / t(w, "n"),
                sum(x[3] for x in v) / n,
                sum(x[2] for x in v) / n,
            ]
            res[f"{run}:{name}"] = dict(
                zip(COLS, map(float, row), strict=True),
                lands={k: q for x in v for k, q in x[1].items()},
            )
            print(f"{run + ' ' + name:20s}" + "".join(f"{q:9.2f}" for q in row), flush=True)
    a.out.write_text(json.dumps(res))


if __name__ == "__main__":
    main()

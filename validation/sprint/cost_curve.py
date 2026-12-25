"""Error against cost: networks of several sizes and two classical bodies, scored the same way.

    uv run python -m validation.sprint.cost_curve --out DIR [--ckpt NAME=PATH ...]

Every body gets the same three trackers and, except plain Basis, the same foot controller. Scored on
cmu_val and, with --real DIR (feet_eval npz files of real headset recordings, never in git), on real
feet. ``basis_steps`` is Basis's upper body with nominal feet under its hips and our controller.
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
from validation.sprint import oracle as O
from validation.sprint import rest as R

J = C.J
STANCE_M = 0.10  # half the distance between nominal feet


def calib_of(z) -> O.Calib:
    n = z["lengths"]
    arm = float(n[J["left_elbow"]] + n[J["left_hand"]])
    return O.Calib(float(z["height"]), arm, 0.35 / 1.7 * float(z["height"]), float(z["floor"]))


def basis(z):
    from validation.sprint.baselines import Basis

    return np.asarray(Basis().predict_clip(z["inputs"].astype(float), calib_of(z)).positions)


def with_steps(pos, z):
    """Nominal feet under the hips, then the foot controller; the upper body stays."""
    from validation.sprint.baselines import _torso_frame

    out, floor = pos.copy(), float(z["floor"])
    frame = _torso_frame(pos)
    side = frame[:, :, 0] * [1.0, 0.0, 1.0]
    side /= np.maximum(np.linalg.norm(side, axis=-1, keepdims=True), 1e-9)
    body = F.BodyPost(z["lengths"], float(z["height"]), floor)
    for t in range(len(pos)):
        p = pos[t].copy()
        for name, s in (("left", 1.0), ("right", -1.0)):
            foot = p[J["hips"]] + s * STANCE_M * side[t]
            foot[1] = floor + 0.055
            p[J[name + "_foot"]] = foot
            p[J[name + "_knee"]] = 0.5 * (foot + p[J["hips"]]) + 0.05 * frame[t, :, 2]
        moved = body.tick(p.tolist(), (1.0, 1.0), frame[t, :, 2].tolist())
        for j, (_, b) in moved.items():
            out[t, j] = b
    return out


def network(z, model):
    import torch

    torch.set_num_threads(1)
    x = z["inputs"].astype(np.float32)
    pred = model.predict_clip_meta(x, calib_of(z), {"dataset": "cmu"})
    rot, root = pred.rotations.astype(float), pred.root_pos.astype(float)
    hands, ok = np.stack([x[:, 7:10], x[:, 14:17]], 1).astype(float), x[:, 22:24] > 0.5
    args = (z["lengths"], model.last_contact, float(z["floor"]), float(z["height"]))
    rot = F.run_clip(rot, root, *args, None, hands, ok)
    return R.fk(rot, root, z["lengths"])


def jitter(p, joints) -> float:
    """Mean size of the third difference, in 100 m/s^3 (the unit of the published tables)."""
    return float(np.linalg.norm(np.diff(p[:, joints], 3, axis=0), axis=-1).mean() * C.FPS**3 / 100)


HEAD_JUMPS = 50.0  # a head this jittery is a tracking fault; people stay under 10
BODY = [J[n] for n in ("hips", "spine", "chest", "left_shoulder", "right_shoulder")]
LEGS = [J[n] for n in ("left_knee", "right_knee", "left_foot", "right_foot")]


def job(a):
    path, name, ckpt = a
    z = dict(np.load(path))
    gt = z["gt"].astype(float)
    if len(gt) < 60:
        return None
    if jitter(z["inputs"][:, None, :3].astype(float), [0]) > HEAD_JUMPS:
        return None  # the headset's own track was broken
    if ckpt:
        from validation.sprint import train

        pos = network(z, train.ModelPredictor.load(Path(ckpt), dev="cpu"))
    else:
        pos = basis(z)
        if name == "basis_steps":
            pos = with_steps(pos, z)
    m = FE.measure(pos, gt, float(z["floor"]), FE.stand_head(z))
    known = [i for i in C.UPPER_IDX if np.isfinite(gt[:, i]).all()]
    hips = 100 * np.linalg.norm(pos[:, 0] - gt[:, 0], axis=-1)
    ok = FE.O3.valid_mask(gt) if known else np.ones(len(gt), bool)
    e = 100 * np.linalg.norm(pos[:, known] - gt[:, known], axis=-1).mean(-1) if known else None
    if ok.any() and "all" in m:
        m["all"]["hips"] = float(hips[ok].sum())
        m["all"]["upper"] = float(e[ok].sum()) if e is not None else np.nan
        whole = 100 * np.linalg.norm(pos - gt, axis=-1).mean(-1)
        m["all"]["body"] = float(whole[ok].sum())
        for k, js in (("jit_trunk", BODY), ("jit_legs", LEGS)):
            m["all"][k] = jitter(pos, js) * int(ok.sum())
            m["all"][k + "_gt"] = jitter(gt, js) * int(ok.sum())
    return name, m


def pool(ms) -> dict:
    out = {}
    for s in ("all", "walk"):
        x = [m[s] for m in ms if s in m]
        n = sum(m["n"] for m in x)
        t = lambda k, x=x: sum(m[k] for m in x)  # noqa: E731
        if not n:
            continue
        out[s] = {
            "min": n / C.FPS / 60,
            "foot": t("foot") / n,
            "prelean": FE.pct(x, "prelean", 50),
            "land": FE.pct(x, "land", 50),
            "stepF1": 2 * t("hit") / max(t("sp") + t("sg"), 1),
            "steps": t("sp") / max(t("sg"), 1),
            "swing": t("swing") / (n / C.FPS / 60),
            "hang": t("hang") / max(t("hang_n") / C.FPS / 60, 1e-9),
            "knee": t("pop") / (n / C.FPS / 60),
        }
        if s == "all":
            out[s] |= {"hips": t("hips") / n, "upper": t("upper") / n, "body": t("body") / n}
            out[s] |= {k: t(k) / n for k in x[0] if k.startswith("jit_")}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cmu", type=Path, default=Path(".cache/feet/flag/cmu/cmu_val"))
    ap.add_argument("--real", type=Path)
    ap.add_argument("--ckpt", nargs="*", default=[], help="NAME=checkpoint")
    ap.add_argument("--classical", action="store_true")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    who = [tuple(x.split("=", 1)) for x in a.ckpt]
    for n, c in who:
        if not Path(c).is_file():
            ap.error(f"no checkpoint for {n}: {c!r}")  # an empty path would score Basis
    who += [("basis", ""), ("basis_steps", "")] if a.classical else []
    res = json.loads(a.out.read_text()) if a.out.exists() else {}
    for data, path in (("cmu_val", a.cmu), ("real", a.real)):
        if path is None:
            continue
        files = sorted(path.glob("*.npz"))[:: a.every if data == "cmu_val" else 1]
        got: dict = {}
        with ProcessPoolExecutor(a.workers) as ex:
            for r in ex.map(job, [(f, n, c) for n, c in who for f in files], chunksize=4):
                if r:
                    got.setdefault(r[0], []).append(r[1])
        for n, ms in got.items():
            res.setdefault(n, {})[data] = pool(ms)
            print(data, n, {k: round(v, 2) for k, v in res[n][data]["all"].items()})
            print("   walk", {k: round(v, 2) for k, v in res[n][data].get("walk", {}).items()})
    a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

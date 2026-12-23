# ruff: noqa: E501
"""RoboMoCap skeletons (BitRobot/robomocap, CC BY 4.0) as canonical clips, and raw model output on them.

    uv run python -m validation.sprint.robomocap --ckpt CK --out DIR --device cpu --workers 6
    uv run python -m validation.sprint.robomocap --build-data   # then train.py --robo-frac
    uv run python -m validation.sprint.feet_eval --raw DIR --sets D01 D08 D09 D10 D11 --methods gt raw lock ctl

Reads only ``motions/skeleton.npz`` and ``metadata/sessions.parquet`` under ``.cache/robomocap``. Not part of
the frozen splits. People are reduced to p00..p13; their names never leave the cache.

Conversion: world Z-up -> Y-up, 120 -> 60 Hz, 23 -> 14 joints. The rest pose already is our T-pose (+Z forward,
left hand +X), and the rotation convention is that of a BVH (a joint's frame carries its children), so a clip
is tagged ``xsens``: the layout the live runtime also assumes. Hips here sit at hip-joint height, unlike Xsens.
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

from validation.sprint import conventions as C
from validation.sprint import oracle as O
from validation.sprint import rest as R
from validation.sprint import splits as S

ROOT = S.REPO / ".cache/robomocap"
ACTIONS = ("D01", "D08", "D09", "D10", "D11")  # stand, kneel, sit on floor, lie on back / front
SOURCE = {
    "hips": "Hips",
    "spine": "Spine2",
    "chest": "Spine3",
    "head": "Head",
    **{f"{s}_shoulder": f"{s.title()}Arm" for s in ("left", "right")},
    **{f"{s}_elbow": f"{s.title()}ForeArm" for s in ("left", "right")},
    **{f"{s}_hand": f"{s.title()}Hand" for s in ("left", "right")},
    **{f"{s}_knee": f"{s.title()}Leg" for s in ("left", "right")},
    **{f"{s}_foot": f"{s.title()}Foot" for s in ("left", "right")},
}
Y_UP = np.array(
    [-np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)]
)  # -90 degrees about X: (x, y, z) -> (x, z, -y)
MIN_VALID_FRAMES = 300


def longest_run(ok: np.ndarray) -> tuple[int, int]:
    d = np.diff(np.concatenate([[0], ok.astype(int), [0]]))
    a, b = np.where(d == 1)[0], np.where(d == -1)[0]
    if not len(a):
        return 0, 0
    i = int(np.argmax(b - a))
    return int(a[i]), int(b[i])


def convert(z, clip_id: str, activity: str) -> C.ClipData | None:
    """One skeleton.npz -> the longest stretch without missing frames, at 60 Hz."""
    names = [str(n) for n in z["joint_names"]]
    idx = [names.index(SOURCE[j]) for j in C.JOINTS]
    pos, rot = z["positions_m"][:, idx].astype(float), z["quaternions_xyzw"][:, idx].astype(float)
    ok = z["valid"] & np.isfinite(pos).all((1, 2)) & np.isfinite(rot).all((1, 2))
    a, b = longest_run(ok)
    if (b - a) // 2 < MIN_VALID_FRAMES:
        return None
    pos, rot = C.qrotate(Y_UP, pos[a:b:2]), C.qnorm(C.qmul(Y_UP, rot[a:b:2]))
    tpose = np.zeros((len(names), 3))
    for j, p in enumerate(z["parents"]):
        if p >= 0:
            tpose[j] = tpose[p] + z["offsets_m"][j]
    _, person, clip = clip_id.split("/")
    return C.ClipData(
        dataset="xsens",
        clip_id=clip_id,
        subject=person,
        clip=clip,
        positions=np.ascontiguousarray(pos),
        rotations=np.ascontiguousarray(rot),
        activity_class=activity,
        environment_split="robomocap",
        source_frame_rate_hz=120.0,
        calib_positions=tpose[idx][None],
    )


def standing_ankle(pos: np.ndarray) -> float:
    """Ankle height while standing: the floor reference the foot code uses. Percentiles over the whole
    take fail here, because ankles rest lower or higher while kneeling, sitting and lying."""
    head = pos[:, C.J["head"], 1]
    up = head > np.percentile(head, 95) - 0.04
    return float(np.median(pos[up][:, [C.J["left_foot"], C.J["right_foot"]], 1].min(1)))


def sessions(actions=ACTIONS) -> list[dict]:
    t = pl.read_parquet(ROOT / "metadata/sessions.parquet")
    people = {p: f"p{i:02d}" for i, p in enumerate(sorted(set(t["participant"])))}
    t = t.filter(pl.col("primitive").is_in(actions)).sort("release_path")
    return [
        {
            "path": ROOT / r["release_path"] / "motions/skeleton.npz",
            "id": f"robomocap/{people[r['participant']]}/{r['primitive']}_{r['release_path'][-3:]}",
            "action": r["primitive"],
        }
        for r in t.iter_rows(named=True)
    ]


def held_out(s: dict) -> str:
    """People, not takes, are held out: p03 and p05 validate, p01 and p08 test, the rest train."""
    person = s["id"].split("/")[1]
    return "val" if person in ("p03", "p05") else "test" if person in ("p01", "p08") else "train"


def build_data() -> None:
    from validation.sprint import train

    clips = {"train": [], "val": []}
    for s in sessions():
        part = held_out(s)
        clip = convert(np.load(s["path"]), s["id"], s["action"]) if part != "test" else None
        if clip is not None:
            clips[part].append(clip)
    for part, cs in clips.items():
        mirrors = (False, True) if part == "train" else (False,)
        train.build_set(f"robo_{part}", [(c, m, None) for m in mirrors for c in cs], workers=6)


def _job(a) -> str:
    s, ckpt, device, variant, out = a
    import torch

    from validation.sprint import train

    if device == "cpu":
        torch.set_num_threads(2)
    clip = convert(np.load(s["path"]), s["id"], s["action"])
    if clip is None:
        return f"{s['id']} skipped: no {MIN_VALID_FRAMES / C.FPS:.0f} s stretch without gaps"
    calib, inputs = O.make_calib(clip), O.make_inputs(clip, variant)
    model = train.ModelPredictor.load(ckpt, dev=device)
    pred = model.predict_clip_meta(inputs, calib, {"dataset": clip.dataset})
    contact = model.last_contact
    assert pred.rotations is not None and pred.root_pos is not None and contact is not None
    d = out / s["action"]
    d.mkdir(parents=True, exist_ok=True)
    np.savez(
        d / (clip.clip_id.replace("/", "__") + ".npz"),
        rot=pred.rotations.astype(np.float32),
        root=pred.root_pos.astype(np.float32),
        contact=contact.astype(np.float32),
        inputs=inputs.astype(np.float32),
        lengths=R.bone_lengths(clip.positions),
        floor=standing_ankle(clip.positions),
        height=calib.height_m,
        gt=clip.positions.astype(np.float32),
        activity=s["action"],
        split=held_out(s),
    )
    return f"{s['id']} {clip.n_frames / C.FPS:.0f}s"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build-data", action="store_true", help="write robo_{train,val} for train.py")
    ap.add_argument("--ckpt", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--actions", nargs="+", default=list(ACTIONS))
    ap.add_argument("--variant", default="clean", choices=O.VARIANTS)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    a = ap.parse_args(argv)
    if a.build_data:
        build_data()
        return 0
    if not a.ckpt or not a.out:
        ap.error("--ckpt and --out are required")
    jobs = [(s, a.ckpt, a.device, a.variant, a.out) for s in sessions(a.actions)]
    with ProcessPoolExecutor(a.workers) as ex:
        for line in ex.map(_job, jobs):
            print(line, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

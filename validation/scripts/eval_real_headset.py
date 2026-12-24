"""Score the live path on real headset recordings that also have pelvis and foot trackers.

The recordings (live capture sessions of 2026, never in git) hold headset, two controllers and
three body trackers. The model gets the first three, calibrated from the session's own T-pose as in
the headset; the body trackers are the truth. Only frames standing up count. Joint positions under
the trackers are taken from the T-pose (hips under the head joint, ankles 4 cm behind the foot
trackers), so differences below about 5 cm mean nothing. Raw headset poses look along -Z, stored
T-poses along +Z (checked: 180 degrees apart in every session). Some sessions had the controllers'
sides swapped; ``uncross`` puts them back from where the head faces.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import polars as pl

from validation.sprint import conventions as C
from validation.sprint.runtime import rotmat_to_quat
from validation.vr_pose_validation import learned_estimator as L
from validation.vr_pose_validation.geometry import Transform
from validation.vr_pose_validation.types import (
    AvatarCalibration,
    GroundingContext,
    TrackedPoseSample,
    TrackerState,
)

ROOT = Path("/mnt/s/code/godot-vr-humanoid-pose/.cache/live_capture_sparseposer")
ROLES = ("head", "left_hand", "right_hand", "pelvis", "left_foot", "right_foot")
EYE_TO_HEAD = np.array([0.0, -0.08, -0.09])  # as in live_tracker_calibration.gd
GRIP_M = 0.08
FLAT = np.array([1.0, 0.0, 1.0])
GAP_S = 1.0  # the runtime starts over after this
WARM_UP_S = 1.5
J = C.J


def _tf(p, m) -> Transform:
    x, y, z = map(float, p)
    a, b, c, w = map(float, rotmat_to_quat(m))
    return Transform((x, y, z), (a, b, c, w))


def load(session: Path):
    """times [T], role -> [T, 7], all valid [T], T-pose role -> (position, matrix), or None."""
    if not (session / "frames.parquet").exists():
        return None
    frames = pl.read_parquet(session / "frames.parquet")
    pose, taken = None, -1.0
    for text in frames["calibration_json"].unique():
        alignment = json.loads(text).get("sparseposer_alignment", {})
        found = alignment.get("role_transforms", {})
        # Some sessions hold several T-poses: use the last one.
        if all(r in found for r in ROLES) and alignment["timestamp_seconds"] > taken:
            taken = alignment["timestamp_seconds"]
            pose = {
                r: (np.array(found[r]["position"]), L._quat_to_mat(np.array(found[r]["rotation"])))
                for r in ROLES
            }
    if pose is None or np.linalg.norm(pose["left_hand"][0] - pose["right_hand"][0]) < 1.2:
        return None
    devices = pl.read_parquet(session / "devices.parquet")
    cols = [f"device_{k}" for k in ("px", "py", "pz", "qx", "qy", "qz", "qw")]
    by_role = {
        r: devices.filter(pl.col("role") == r).unique("timestamp_seconds").sort("timestamp_seconds")
        for r in ROLES
    }
    t = by_role["head"]["timestamp_seconds"].to_numpy()
    for r in ROLES:
        t = np.intersect1d(t, by_role[r]["timestamp_seconds"].to_numpy())
    rows = {r: np.searchsorted(by_role[r]["timestamp_seconds"].to_numpy(), t) for r in ROLES}
    data = {r: by_role[r].select(cols).to_numpy()[rows[r]] for r in ROLES}
    valid = np.all([by_role[r]["valid"].to_numpy()[rows[r]] for r in ROLES], axis=0)
    return t, data, valid, pose


def crossed(left, right, head_forward) -> bool:
    """Is the left one on the right of where the head faces, in most frames?"""
    to_left = np.cross([0.0, 1.0, 0.0], head_forward)
    return bool(np.mean(np.sum((left - right) * to_left * FLAT, axis=-1) < 0) > 0.5)


def uncross(data, pose) -> list[str]:
    """Swap mislabelled pairs in place; the T-pose and the frames are judged separately."""
    head = np.array([L._quat_to_mat(q) for q in data["head"][:, 3:]])
    done = []
    for a, b in (("left_hand", "right_hand"), ("left_foot", "right_foot")):
        if crossed(data[a][:, :3], data[b][:, :3], -head[:, :, 2]):
            data[a], data[b] = data[b], data[a]
            done.append(a[5:] + " in frames")
        if crossed(pose[a][0], pose[b][0], pose["head"][1][:, 2]):
            pose[a], pose[b] = pose[b], pose[a]
            done.append(a[5:] + " in T-pose")
    return done


def calibrate(pose):
    """The same measurement as body_from_tpose in live_tracker_calibration.gd."""
    across = (pose["left_hand"][0] - pose["right_hand"][0]) * FLAT
    span = float(np.linalg.norm(across))
    left = across / span
    forward = np.array([-left[2], 0.0, left[0]])
    head = pose["head"][1]
    joint = pose["head"][0] + head @ EYE_TO_HEAD
    h = float(joint[1])
    body = np.stack([left, [0.0, 1.0, 0.0], forward], axis=1)
    to_wrist = {}
    for side, out in (("left", left), ("right", -left)):
        m = pose[side + "_hand"][1]
        to_wrist[side] = _tf(m.T @ (-out * GRIP_M), m.T @ body)
    arm = 0.5 * (span - 2 * GRIP_M - L.SHOULDER_PER_HEIGHT * h)
    good_arm = abs(arm / (L.ARM_PER_HEIGHT * h) - 1) <= 0.2
    x, y, z = EYE_TO_HEAD
    calibration = AvatarCalibration(
        human_height_m=h,
        bone_lengths_m={"arm_length": arm} if good_arm else {},
        eye_to_head=Transform((x, y, z), (0.0, 0.0, 0.0, 1.0)),
        left_controller_to_wrist=to_wrist["left"],
        right_controller_to_wrist=to_wrist["right"],
    )
    to_joint = {
        r: pose[r][1].T @ ((joint - pose[r][0]) * FLAT if r == "pelvis" else -0.04 * forward)
        for r in ("pelvis", "left_foot", "right_foot")
    }
    return calibration, to_joint


def run(job) -> np.ndarray | None:
    """[N, 5]: hips, left foot, right foot error, ankles ahead of head shown, true (cm)."""
    session, model, flag, drawn, post = job
    loaded = load(session)
    if loaded is None:
        return None
    t, data, valid, pose = loaded
    uncross(data, pose)
    calibration, to_joint = calibrate(pose)
    est = L.LearnedEstimator(
        model_path=model, threads=1, skeleton=flag, frame="godot", stats_every=0, post=post
    )
    est.skeleton = drawn  # bone template; the model input was set above
    rows, first, last = [], 0.0, -1e9
    for k, now in enumerate(t):
        if not valid[k]:
            continue
        if now - last > GAP_S:
            est.reset()
            first = now
        last = now
        head = L._quat_to_mat(data["head"][k][3:]) @ L._ry(180.0)
        at = data["head"][k][:3]
        left, right = (
            TrackerState(r, _tf(data[r][k][:3], L._quat_to_mat(data[r][k][3:])))
            for r in ("left_hand", "right_hand")
        )
        sample = TrackedPoseSample(float(now), TrackerState("head", _tf(at, head)), left, right)
        frame = est.estimate(sample, calibration, GroundingContext())
        joint = at + head @ EYE_TO_HEAD
        # Standing by the calibrated height, so a seated session cannot pass as standing.
        if now - first < WARM_UP_S or joint[1] < 0.93 * calibration.human_height_m:
            continue
        p = {j: np.array(frame.joints[j].transform.position) for j in C.JOINTS}
        true = {r: data[r][k][:3] + L._quat_to_mat(data[r][k][3:]) @ o for r, o in to_joint.items()}
        forward = head[:, 2] * FLAT
        forward /= np.linalg.norm(forward)
        errors = [
            float(np.linalg.norm((p[a] - true[b]) * FLAT))
            for a, b in (("hips", "pelvis"), ("left_foot",) * 2, ("right_foot",) * 2)
        ]
        ahead = [
            float((0.5 * (x["left_foot"] + x["right_foot"]) - joint) @ forward) for x in (p, true)
        ]
        rows.append(errors + ahead)
    return 100 * np.array(rows) if len(rows) >= 30 else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sessions", type=Path, default=ROOT)
    ap.add_argument("--model", help="ONNX export (default: live)")
    ap.add_argument("--no-post", action="store_true", help="without the foot controller")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    sessions = []
    for path in sorted(a.sessions.glob("session=*")):
        loaded = load(path)
        if loaded is None:
            continue
        sessions.append(path)
        t, data, _, pose = loaded
        swapped = ", ".join(uncross(data, pose))
        print(f"{path.name[-15:]}: {len(t)} frames, {1 / np.median(np.diff(t)):.0f} Hz", swapped)
    print("flag | drawn bones | frames | hips cm | feet cm | ankles ahead: shown, true")
    by: dict = {}
    # Not fork: polars threads would leave locks held in the children.
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as pool:
        for flag in ("cmu", "xsens"):
            for drawn in ("cmu", "xsens"):
                jobs = [(s, a.model, flag, drawn, not a.no_post) for s in sessions]
                got = by[flag, drawn] = [x for x in pool.map(run, jobs) if x is not None]
                r = np.concatenate(got)
                print(
                    f"{flag} | {drawn} | {len(r)} | {r[:, 0].mean():.1f} | "
                    f"{r[:, 1:3].mean():.1f} | {r[:, 3].mean():.1f}, {r[:, 4].mean():.1f}",
                    flush=True,
                )
    for drawn in ("cmu", "xsens"):
        feet = [np.array([x[:, 1:3].mean() for x in by[f, drawn]]) for f in ("xsens", "cmu")]
        d = feet[0] - feet[1]
        print(
            f"feet, xsens flag minus cmu flag, {drawn} bones: median {np.median(d):.1f} cm, "
            f"lowest {d.min():.1f}; cmu better in {(d > 0).sum()} of {len(d)} sessions"
        )


if __name__ == "__main__":
    main()

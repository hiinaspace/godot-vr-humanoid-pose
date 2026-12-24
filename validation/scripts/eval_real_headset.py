"""Score the live path on real headset recordings that also have pelvis and foot trackers.

The recordings (live capture sessions of 2026, never in git) hold headset, two controllers and
three body trackers. The model gets the first three, calibrated from the session's own T-pose as in
the headset; the body trackers are the truth. Only frames standing up count. Joint positions under
the trackers are taken from the T-pose (hips under the head joint, ankles 4 cm behind the foot
trackers), so differences below about 5 cm mean nothing.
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
GAP_S = 0.3  # a new clip starts after this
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


def calibrate(pose):
    """The same measurement as body_from_tpose in live_tracker_calibration.gd."""
    across = (pose["left_hand"][0] - pose["right_hand"][0]) * FLAT
    span = float(np.linalg.norm(across))
    left = across / span
    forward = np.array([-left[2], 0.0, left[0]])
    head = pose["head"][1]
    if head[:, 2] @ forward < 0:  # sessions stored the head either way round
        head = head @ L._ry(180.0)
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
    """[N, 5]: head-joint height (m); hips, feet error, ankles ahead of head shown, true (cm)."""
    session, model, skeleton, post = job
    loaded = load(session)
    if loaded is None:
        return None
    t, data, valid, pose = loaded
    calibration, to_joint = calibrate(pose)
    est = L.LearnedEstimator(
        model_path=model, threads=1, skeleton=skeleton, frame="godot", stats_every=0, post=post
    )
    rows, last, first = [], -1e9, 0.0
    for k, now in enumerate(t):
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
        if now - first < WARM_UP_S or not valid[k]:
            continue
        p = {j: np.array(frame.joints[j].transform.position) for j in C.JOINTS}
        true = {r: data[r][k][:3] + L._quat_to_mat(data[r][k][3:]) @ o for r, o in to_joint.items()}
        joint = at + head @ EYE_TO_HEAD
        forward = head[:, 2] * FLAT
        forward /= np.linalg.norm(forward)

        def off(a, b):
            return 100 * float(np.linalg.norm((a - b) * FLAT))

        feet = [off(p[f], true[f]) for f in ("left_foot", "right_foot")]
        shown = 0.5 * (p["left_foot"] + p["right_foot"]) - p["head"]
        real = 0.5 * (true["left_foot"] + true["right_foot"]) - joint
        rows.append(
            (joint[1], off(p["hips"], true["pelvis"]), np.mean(feet))
            + (100 * float(shown @ forward), 100 * float(real @ forward))
        )
    if len(rows) < 30:
        return None
    out = np.array(rows)
    return out[out[:, 0] > 0.93 * np.percentile(out[:, 0], 95)]  # standing


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sessions", type=Path, default=ROOT)
    ap.add_argument("--model", action="append", help="ONNX export, repeatable (default: live)")
    ap.add_argument("--skeleton", action="append", choices=("cmu", "xsens"))
    ap.add_argument("--no-post", action="store_true", help="also score without the foot controller")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    sessions = sorted(p for p in a.sessions.glob("session=*") if load(p) is not None)
    print(f"{len(sessions)} sessions with a T-pose and body trackers")
    print("model | skeleton | controller | frames | hips cm | feet cm | ankles ahead: shown, true")
    # Not fork: polars threads would leave locks held in the children.
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as pool:
        for model in a.model or [None]:
            for skeleton in a.skeleton or ["cmu", "xsens"]:
                for post in [True, False] if a.no_post else [True]:
                    jobs = [(s, model, skeleton, post) for s in sessions]
                    r = np.concatenate([x for x in pool.map(run, jobs) if x is not None])
                    name = Path(model).stem if model else "live"
                    print(
                        f"{name} | {skeleton} | {post} | {len(r)} | {r[:, 1].mean():.1f} | "
                        f"{r[:, 2].mean():.1f} | {r[:, 3].mean():.1f}, {r[:, 4].mean():.1f}",
                        flush=True,
                    )


if __name__ == "__main__":
    main()

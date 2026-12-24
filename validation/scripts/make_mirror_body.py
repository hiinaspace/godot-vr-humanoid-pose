"""Turn a recorded clip into headset and controller poses for the scripted mirror test.

Writes JSON for godot_mirror/tests/mirror_scenario.py: a T-pose of the same person, then the clip,
turned so it starts at the origin looking along -Z (towards the mirror).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from validation.sprint import conventions as C
from validation.sprint import oracle as O
from validation.sprint import runtime as RT
from validation.sprint import splits as S
from validation.vr_pose_validation.learned_estimator import _quat_to_mat, _ry

EYE_TO_HEAD = np.array([0.0, -0.08, -0.09])  # as in live_tracker_calibration.gd
GRIP = 0.08
OUT = {"left": np.array([1.0, 0.0, 0.0]), "right": np.array([-1.0, 0.0, 0.0])}
# Arbitrary controller axes: the T-pose has to work them out.
HOLD = {
    "left": _quat_to_mat(np.array([0.2, 0.5, -0.1, 0.83])),
    "right": _quat_to_mat(np.array([-0.3, 0.1, 0.6, 0.7])),
}


def devices(p: np.ndarray, r: np.ndarray) -> dict[str, list[float]]:
    """Joint positions and rotations of one frame -> OpenXR poses (xyz, xyzw)."""
    head = r[C.J["head"]]
    out = {"head": (p[C.J["head"]] - head @ EYE_TO_HEAD, head @ _ry(180.0))}
    for side, away in OUT.items():
        wrist = r[C.J[side + "_hand"]]
        out[side] = (p[C.J[side + "_hand"]] + wrist @ (away * GRIP), wrist @ HOLD[side])
    return {
        k: [round(float(v), 5) for v in (*at, *RT.rotmat_to_quat(m))] for k, (at, m) in out.items()
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clip", required=True, help="clip id from validation.sprint.splits")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    clip = C.load_clip(S.clip_path(a.clip))
    cal = O.make_calib(clip)
    i0 = int(a.start * C.FPS)
    pos = clip.positions[i0 : i0 + int(a.seconds * C.FPS)].astype(float)
    quats = clip.rotations[i0 : i0 + int(a.seconds * C.FPS)].astype(float)
    rot = np.array([[_quat_to_mat(q) for q in frame] for frame in quats])
    look = rot[0, C.J["head"]][:, 2]
    turn = _ry(180.0 - np.degrees(np.arctan2(look[0], look[2])))
    origin = pos[0, C.J["head"]] * (1.0, 0.0, 1.0)  # both datasets have the floor at y = 0
    pos = (pos - origin) @ turn.T
    rot = turn @ rot

    h, arm, shoulder = cal.height_m, cal.arm_length_m, cal.shoulder_width_m
    tp = np.zeros((C.NJ, 3))
    tp[C.J["head"]] = (0.0, h, 0.0)
    for side, away in OUT.items():
        tp[C.J[side + "_hand"]] = _ry(180.0) @ (away * (shoulder / 2 + arm)) + (0.0, h - 0.15, 0.0)
    tr = np.repeat(_ry(180.0)[None], C.NJ, 0)
    a.out.write_text(
        json.dumps(
            {
                "clip": a.clip,
                "height_m": h,
                "joints": C.JOINTS,
                "tpose": devices(tp, tr),
                "frames": [devices(p, r) for p, r in zip(pos, rot, strict=True)],
                "truth": np.round(pos, 4).tolist(),
            }
        )
    )
    print(f"{a.out}: {len(pos)} frames of {a.clip}, head joint {h:.2f} m")


if __name__ == "__main__":
    main()

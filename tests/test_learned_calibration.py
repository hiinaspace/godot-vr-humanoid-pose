"""Device poses -> model trackers: eye point, controller grips, floor (learned_estimator._raw)."""

from typing import cast

import numpy as np

from validation.vr_pose_validation import learned_estimator as L
from validation.vr_pose_validation.geometry import Transform
from validation.vr_pose_validation.types import AvatarCalibration, TrackedPoseSample, TrackerState


def _rot(rng):
    q = rng.normal(size=4)
    return q / np.linalg.norm(q)


def _tr(p, q):
    x, y, z = map(float, p)
    a, b, c, w = map(float, q)
    return Transform((x, y, z), (a, b, c, w))


def _state(p, q):
    return TrackerState("head", _tr(p, q))


def test_calibrated_devices_give_back_the_training_trackers():
    rng = np.random.default_rng(0)
    est = object.__new__(L.LearnedEstimator)
    est.frame = "godot"
    M, Q = L._quat_to_mat, L.RT.rotmat_to_quat
    floor, eye = 0.3, np.array([0.0, -0.08, -0.09])
    to_wrist = {s: (rng.normal(size=3) * 0.1, _rot(rng)) for s in ("left", "right")}
    cal = AvatarCalibration(
        eye_to_head=_tr(eye, (0, 0, 0, 1)),
        left_controller_to_wrist=_tr(*to_wrist["left"]),
        right_controller_to_wrist=_tr(*to_wrist["right"]),
    )
    for _ in range(20):
        joint, hq = rng.normal(size=3), _rot(rng)
        states, want = [_state(joint - M(hq) @ eye, hq)], [(joint + [0, 0.08, 0], hq)]
        for s in ("left", "right"):
            wrist, wq = rng.normal(size=3), _rot(rng)
            dev = M(wq) @ M(to_wrist[s][1]).T
            states.append(_state(wrist - dev @ to_wrist[s][0], Q(dev)))
            want.append((wrist, wq))
        raw = est._raw(TrackedPoseSample(0.0, *states), cal, floor)
        for k, (p, q) in enumerate(want):
            ps, qs = L.RT.TRACKERS[k]
            np.testing.assert_allclose(raw[ps], np.asarray(p) - [0, floor, 0], atol=1e-6)
            np.testing.assert_allclose(M(raw[qs]), M(q), atol=1e-6)


def test_measured_identity_is_not_the_uncalibrated_fallback():
    est = object.__new__(L.LearnedEstimator)
    est.frame = "godot"
    s = TrackedPoseSample(0.0, *[_state((k, 1.0, 0.0), (0, 0, 0, 1)) for k in range(3)])
    same = _tr((0, 0, 0), (0, 0, 0, 1))
    measured = AvatarCalibration(left_controller_to_wrist=same, right_controller_to_wrist=same)
    qs = L.RT.TRACKERS[1][1]
    np.testing.assert_allclose(est._raw(s, measured)[qs], (0, 0, 0, 1), atol=1e-9)
    assert abs(est._raw(s, AvatarCalibration())[qs][1]) > 0.7


def test_model_frame_is_passed_through():
    est = object.__new__(L.LearnedEstimator)
    est.frame = "model"
    s = [_state((k, 1.0, 0.0), (0, 0, 0, 1)) for k in range(3)]
    cal = AvatarCalibration(eye_to_head=_tr((0, -0.08, -0.09), (0, 0, 0, 1)))
    raw = est._raw(TrackedPoseSample(0.0, *s), cal)
    np.testing.assert_allclose(raw[L.RT.TRACKERS[0][0]], (0, 1, 0))


def test_drawn_body_fits_the_measured_person():
    """The drawn arms are as long as measured, and standing straight reaches the floor."""
    from validation.sprint import conventions as C

    est = object.__new__(L.LearnedEstimator)
    est.height_override, est._cal_key, est.skeleton = None, None, "cmu"

    class Runtime:
        joints = C.JOINTS

        def set_calibration(self, _):
            pass

    est.rt = cast(L.RT.LearnedRuntime, Runtime())
    h, arm = 1.6, 0.55
    est._calibrate(AvatarCalibration(human_height_m=h, bone_lengths_m={"arm_length": arm}))
    b = dict(zip(C.JOINTS, est._lengths, strict=True))
    arms = [b[s + "_elbow"] + b[s + "_hand"] for s in ("left", "right")]
    np.testing.assert_allclose(np.mean(arms), arm, atol=1e-6)  # the template is 1 cm uneven
    chain = b["spine"] + b["chest"] + b["head"] + b["left_knee"] + b["left_foot"]
    ankle = 0.064  # standing ankle height in the CMU recordings
    np.testing.assert_allclose(chain + ankle, h, atol=0.03)

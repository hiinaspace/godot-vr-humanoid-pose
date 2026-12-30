"""Round 5: foot controller (feet.py) and the stateful streaming runtime."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from validation.sprint import conventions as C
from validation.sprint import feet as F
from validation.sprint import rest as R
from validation.sprint import runtime as RT

J = C.J
DT = 1 / 60


def lengths():
    return np.linalg.norm(C.template_offsets("xsens", 1.7, 0.58), axis=-1)


def drive(path, contact: Any = (1.0, 1.0), head=None, n=240, cfg=None):
    """path(t) -> hips [x, z]; model feet hang 10 cm beside the hips. Returns feet [T,2,3]."""
    ctl, out, modes = F.FootController(cfg), [], []
    for i in range(n):
        x, z = path(i * DT)
        h = 1.6 if head is None else head(i * DT)
        feet = [[x + 0.1, 0.02, z], [x - 0.1, 0.02, z]]
        c = contact(i * DT) if callable(contact) else contact
        ctl_out = ctl.targets(feet, [x, h * 0.55, z], [x, h, z], c, 0.0, 1.6, 0.92)
        out.append(ctl_out)
        modes.append((ctl.body, ctl.feet[0].mode, ctl.feet[1].mode))
    return np.array(out), modes


def test_standing_still_never_moves_a_foot():
    sway = lambda t: (0.03 * math.sin(2.1 * t), 0.04 * math.sin(1.3 * t))  # noqa: E731
    out, _ = drive(sway, n=600)
    assert np.abs(np.diff(out[..., [0, 2]], axis=0)).max() == 0.0


def test_walking_plants_are_exact_and_steps_alternate():
    out, modes = drive(lambda t: (0.0, 1.0 * t), n=360)
    planted = np.array([[m[1] == F.PLANTED, m[2] == F.PLANTED] for m in modes])
    d = np.linalg.norm(np.diff(out[..., [0, 2]], axis=0), axis=-1)
    both = planted[1:] & planted[:-1]
    assert d[both].max() < 1e-12  # a planted foot does not slide at all
    assert planted[120:].any(1).all()  # steady walking: never both in the air
    starts = [
        (i, k) for k in (0, 1) for i in range(1, 360) if planted[i - 1, k] and not planted[i, k]
    ]
    order = [k for _, k in sorted(starts)]
    assert len(order) >= 6 and all(a != b for a, b in zip(order, order[1:], strict=False))
    assert np.abs(out[-1, :, 2] - 6.0).max() < 0.7  # the feet keep up with the body


def test_low_crouch_walk_still_steps():
    out, modes = drive(lambda t: (0.0, 0.6 * t), head=lambda t: 0.85, n=360)
    assert {m[0] for m in modes[60:]} == {F.STAND}
    assert max(
        np.linalg.norm(np.diff(out[60:, k][:, [0, 2]], axis=0), axis=-1).max() for k in (0, 1)
    )
    still = np.linalg.norm(np.diff(out[60:, :, [0, 2]], axis=0), axis=-1) == 0
    assert still.any(1).mean() > 0.95  # one foot is always planted


def test_sitting_on_the_floor_frees_the_feet():
    _, modes = drive(lambda t: (0.0, 0.0), head=lambda t: 1.6 if t < 1 else 0.7, n=240)
    assert modes[30] == (F.STAND, F.PLANTED, F.PLANTED)
    assert modes[-1] == (F.LOW, F.FREE, F.FREE)


def test_jump_is_airborne_and_lands():
    head = lambda t: 1.6 + (max(0.0, 2.2 * (t - 1) - 4.9 * (t - 1) ** 2) if t > 1 else 0)  # noqa: E731
    air = lambda t: (0.0, 0.0) if 0.9 < t < 1.45 else (1.0, 1.0)  # noqa: E731
    _, modes = drive(lambda t: (0.0, 0.0), contact=air, head=head, n=180)
    assert F.AIR in {m[0] for m in modes}
    assert modes[-1] == (F.STAND, F.PLANTED, F.PLANTED)


def test_leg_solve_keeps_bone_lengths_and_never_snaps_straight():
    hip, fwd, pole, knees = [0.0, 0.9, 0.0], [0.0, 0.0, 1.0], None, []
    for i in range(200):
        t = [0.0, 0.0, 0.0 + i * 0.004]  # slides out of reach
        k, f, pole = F.solve_leg(hip, [0.0, 0.45, 0.02], t, 0.44, 0.44, pole, fwd)
        assert math.dist(hip, k) == pytest.approx(0.44, abs=1e-6)
        assert math.dist(k, f) == pytest.approx(0.44, abs=1e-6)
        assert math.dist(hip, f) < 0.88
        knees.append(k)
    assert np.linalg.norm(np.diff(knees, axis=0), axis=-1).max() < 0.02


def test_foot_is_kept_a_foldable_distance_from_the_hip():
    g = F.clear_hip([0.0, 0.2, 0.0], [0.02, 0.0, 0.0], 0.88, [0.0, 0.0, 1.0])
    assert math.dist([0.02 + g[0], 0.0, g[1]], [0.0, 0.2, 0.0]) == pytest.approx(F.FOLD * 0.88)


def test_fold_correction_never_teleports_the_foot():
    ln = lengths()
    bp, last = F.BodyPost(ln, 1.7), None
    full = ln[J["left_knee"]] + ln[J["left_foot"]]
    for i in range(200):  # the foot travels straight under a very low hip, back to front
        pos = [[0.0, 0.2 + 0.05 * j, 0.0] for j in range(C.NJ)]
        bp.ctl.targets = lambda *a, z=-0.5 + i * 0.005: [[0.0, 0.0, z], [0.1, 0.0, 0.4]]  # ty:ignore[invalid-assignment]
        foot = bp.tick(pos, (1.0, 1.0), [0.0, 0.0, 1.0])[J["left_foot"]][1]
        if last is not None:
            assert math.dist(foot, last) < 0.08
        last = foot
    assert full > 0.5


def test_heel_rise_is_continuous():
    ys = [
        F.heel_rise(
            [0.0, 0.95, 0.0],
            [0.0, 0.0, 0.001 * i],
            0.9,
        )[1]
        for i in range(900)
    ]
    assert max(ys) > 0.02 and np.abs(np.diff(ys)).max() < 0.004


def test_matrix_aim_matches_quaternion_aim():
    rng = np.random.default_rng(1)
    for _ in range(20):
        q = C.qnorm(rng.normal(size=4))
        m = np.stack([C.qrotate(q, e) for e in np.eye(3)], 1)
        p, n = rng.normal(size=3), rng.normal(size=3)
        got = F.aim(m, J["left_knee"], p, n) @ R.REST_DIRS[J["left_knee"]]
        np.testing.assert_allclose(got, (n - p) / np.linalg.norm(n - p), atol=1e-9)


@pytest.fixture(scope="module")
def stream_rt(tmp_path_factory):
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnxruntime")
    from validation.sprint import export_onnx as X
    from validation.sprint import train as T

    torch.manual_seed(0)
    model = T.HMDPoser(d=32, heads=4, ff=64, nout=T.OUT + 2).eval()
    cfg = dict(model="hmdposer", window=40, streaming=True, contact_loss=1.0)
    d = tmp_path_factory.mktemp("s")
    torch.save(dict(cfg=cfg, model=model.state_dict()), d / "m.pt")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(X, "load_checkpoint", lambda p: (model, cfg, {}, T.OUT + 2))
        X.export(d / "m.pt", d / "m.onnx")
    return model, cfg, d / "m.onnx"


def raw_stream(n, seed=0):
    rng = np.random.default_rng(seed)
    base = [0.3, 1.65, -0.2, 0, 0, 0, 1, 0.5, 1.2, 0.2, 0, 0, 0, 1, 0.1, 1.2, 0.3, 0, 0, 0, 1]
    x = np.array(base + [1, 1, 1]) + np.cumsum(rng.normal(0, 0.004, (n, 24)), 0)
    x[:, 21:] = 1
    for _, qs in RT.TRACKERS:
        x[:, qs] /= np.linalg.norm(x[:, qs], axis=-1, keepdims=True)
    return x.astype(np.float32).astype(np.float64)


@pytest.mark.parametrize("post", [False, True])
def test_stream_runtime_equals_offline(stream_rt, post):
    from validation.sprint import oracle as O
    from validation.sprint import train as T

    model, cfg, path = stream_rt
    x, L, cal = raw_stream(150), lengths(), O.Calib(1.7, 0.58, 0.35)
    pred = T.ModelPredictor(model, cfg, "t", dev="cpu")
    off = pred.predict_clip_meta(x, cal, {"dataset": "xsens"})
    rot = off.rotations
    if post:
        hands = np.stack([x[:, 7:10], x[:, 14:17]], 1)
        rot = F.run_clip(rot, off.root_pos, L, pred.last_contact, 0.0, 1.7, hands=hands)
    want = R.fk(rot, off.root_pos, L)
    rt = RT.LearnedRuntime(path, post=post)
    rt.set_calibration((1.7, 0.58, 0.35))
    got = np.stack([rt.step(k / 60, x[k], L).positions for k in range(len(x))])
    np.testing.assert_allclose(got, want, atol=2e-4)
    rt.reset()  # a new session starts from a clean state
    np.testing.assert_allclose(rt.step(9.0, x[0], L).positions, got[0], atol=1e-9)


def test_stream_runtime_at_90hz_ticks_at_60(stream_rt):
    rt = RT.LearnedRuntime(stream_rt[2], post=True)
    rt.set_calibration((1.7, 0.58, 0.35))
    x, L = raw_stream(180, 3), lengths()
    ticks = [rt.step(k / 90, x[k], L).timing["ticks"] for k in range(180)]
    assert set(ticks) <= {0, 1} and sum(ticks) == 120
    # between ticks the body follows the head
    r = rt.step(180 / 90 + 0.001, x[-1] + np.r_[0.01, np.zeros(23)], L)
    assert np.isfinite(r.positions).all() and np.isfinite(r.global_rot).all()


def test_drawing_more_frames_does_not_change_the_state(stream_rt):
    x, L, last = raw_stream(121, 5), lengths(), []
    for per_tick in (1, 3):  # 60 Hz, and 180 Hz holding each sample
        rt = RT.LearnedRuntime(stream_rt[2], post=True)
        rt.set_calibration((1.7, 0.58, 0.35))
        for k in range(121):
            for j in range(per_tick):
                r = rt.step(k / 60 + j * 1e-4, x[k], L)
        last.append(r.positions)
    np.testing.assert_allclose(last[0], last[1], atol=1e-6)


def test_recalibrating_between_ticks_does_not_crash(stream_rt):
    rt = RT.LearnedRuntime(stream_rt[2], post=True)
    rt.set_calibration((1.7, 0.58, 0.35))
    x, L = raw_stream(5), lengths()
    rt.step(0.0, x[0], L)
    rt.set_calibration((1.8, 0.6, 0.36))
    assert rt.step(0.002, x[1], L * 1.05).timing["ticks"] == 0


def test_false_swings_forgive_a_late_step_but_not_an_invented_one():
    from validation.sprint import feet_eval as E

    still = np.zeros((240, 2, 3))
    moved = still.copy()
    moved[100:, 0, 0] = 0.3
    assert E.false_swings(still, still).sum() == 0
    assert E.false_swings(moved, still).sum() == 1  # the real foot never moved
    late = still.copy()
    late[115:, 0, 0] = 0.3
    assert E.false_swings(late, moved).sum() == 0  # same step, 0.25 s late


def test_follow_catches_a_frozen_foot_that_false_swings_misses():
    from validation.sprint import feet_eval as E

    still = np.zeros((240, 2, 3))
    moved = still.copy()
    moved[100:, 0, 0] = 0.3
    assert E.false_swings(still, moved).sum() == 0
    moves, hits = E.follow(still, moved)
    assert moves.sum() > 0 and hits.sum() == 0
    moves, hits = E.follow(moved, moved)
    assert (moves == hits).all()
    assert E.follow(moved, still)[0].sum() == 0


def _start_walking(cfg):
    """Stand 1 s, then walk at 1 m/s: how far the body gets past its feet before the first step."""
    x = lambda t: (0.0, max(0.0, t - 1.0))  # noqa: E731
    out, modes = drive(x, n=240, cfg=cfg)
    first = next(i for i, m in enumerate(modes) if F.SWING in m[1:])
    return x(first * DT)[1] - out[first, :, 2].max()


def test_walking_off_steps_before_the_body_hangs_over():
    new, old = _start_walking(None), _start_walking(F.FeetConfig(**F.ROUND5))
    assert new < 0.12 < old  # S, 2026-12-24: "too much leaning vs stepping into place"


def test_a_foot_out_of_reach_steps_instead_of_hanging():
    """The body stops 30 cm past one foot; the raised heel must not be the resting pose."""

    def lifted(cfg):
        L = lengths()
        body = F.BodyPost(L, 1.6, cfg=cfg)
        hip = body.leg * 1.0
        pos = np.zeros((C.NJ, 3))
        pos[:, 1] = 1.0
        ys = []
        for i in range(240):
            z = 0.30 * min(1.0, max(0.0, i - 60) / 30)
            pos[J["hips"]], pos[J["head"]] = (0.0, hip, z), (0.0, 1.6, z)
            for s, x in (("left", 0.1), ("right", -0.1)):
                pos[J[s + "_knee"]] = (x, 0.5, z + 0.03)
                pos[J[s + "_foot"]] = (x, 0.05, 0.5 * z + 0.05)  # the model lags behind the body
            moved = body.tick(pos.tolist(), (1.0, 1.0), (0.0, 0.0, 1.0))
            ys.append([moved[J[s + "_foot"]][1][1] for s in ("left", "right")])
        return np.max(ys[-60:]) - np.min(ys[:60])

    assert lifted(None) < 0.035 < lifted(F.FeetConfig(**F.ROUND5))


def test_step_faults_tell_a_late_step_a_lean_and_a_hanging_foot():
    from validation.sprint import feet_eval as E

    n, head = 360, np.zeros((360, 3))
    head[:, 1] = 1.6
    head[:, 2] = np.clip((np.arange(n) - 100) / 60, 0, 0.4)
    real = np.zeros((n, 2, 3))
    real[:, 0, 0], real[:, 1, 0] = 0.1, -0.1
    real[..., 1] = 0.06
    ramp = lambda at: 0.4 * np.clip((np.arange(n) - at) / 18, 0, 1)  # noqa: E731
    late = real.copy()
    for k in (0, 1):
        real[:, k, 2], late[:, k, 2] = ramp(100 + 20 * k), ramp(124 + 20 * k)
    sel = np.ones(n, bool)
    same, off = (E.step_faults(x, head, real, sel, 0.06) for x in (real, late))
    assert max(map(abs, same["late"])) == 0 and max(same["land"]) == 0 and same["hang"] == 0
    assert np.allclose(off["late"], 0.4, atol=0.02) and np.mean(off["lean"]) > np.mean(same["lean"])
    stuck = real.copy()
    stuck[200:260, 0, 1] = 0.12
    assert abs(E.step_faults(stuck, head, real, sel, 0.06)["hang"] - 1.0) < 0.05


def heading(m):
    return math.atan2(m[0, 2], m[2, 2])


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def test_a_planted_foot_keeps_its_direction_and_steps_when_the_hips_turn_far():
    ctl, yaws, modes = F.FootController(), [], []
    for i in range(360):
        a = math.radians(min(90.0, i * 0.5))  # turning on the spot, 30 degrees a second
        feet = [[0.1 * math.cos(a), 0.05, -0.1 * math.sin(a)]]
        feet.append([-feet[0][0], 0.05, -feet[0][2]])
        ctl.targets(feet, [0, 0.88, 0], [0, 1.6, 0], (1.0, 1.0), 0.0, 1.6, 0.92, [a, a, a])
        yaws.append([f.yaw for f in ctl.feet])
        modes.append([f.mode for f in ctl.feet])
    y, m = np.array(yaws), np.array(modes)
    still = (m[1:] == F.PLANTED) & (m[:-1] == F.PLANTED)
    assert np.abs(np.diff(y, axis=0))[still].max() == 0.0
    assert np.degrees(y[-1]).min() > 40.0  # but both feet followed the turn


def test_turning_a_foot_leaves_the_shin_alone():
    j = J["left_foot"]
    m = F.turn_foot(rot_y(0.3), j, 0.9)
    assert np.allclose(m @ R.REST_DIRS[j], rot_y(0.3) @ R.REST_DIRS[j])
    assert abs(heading(m) - 0.9) < 0.01


def test_a_swinging_foot_clears_the_standing_shoe():
    ctl = F.FootController()
    for i in range(300):  # the model walks its left foot onto the right one
        x = 0.12 - 0.22 * min(1.0, i / 120)
        feet = [[x, 0.05, 0.3 * min(1.0, i / 120)], [-0.1, 0.05, 0.25]]
        at = ([0, 0.88, 0.1], [0, 1.6, 0.1], (0.0, 1.0), 0.0, 1.6, 0.92)
        ctl.targets(feet, *at, [0.0, 0.0, 0.0])
    a, b = (F.shoe_line(f.p[0], f.p[2], f.yaw) for f in ctl.feet)
    assert ctl.feet[0].p[2] > 0.1  # it did step
    assert F.shoe_distance(a, b) > 0.09


def test_a_body_that_stops_with_its_feet_together_steps_out_once():
    def stand(cfg):
        ctl, modes = F.FootController(F.FeetConfig(**cfg)), []
        for i in range(240):  # the feet start 12 cm apart, the model then wants 24
            w = 0.06 if i < 5 else 0.12
            feet = [[w, 0.05, 0.0], [-w, 0.05, 0.0]]
            ctl.targets(
                feet, [0, 0.88, 0], [0, 1.6, 0], (1.0, 1.0), 0.0, 1.6, 0.92, [0.0, 0.0, 0.0]
            )
            modes.append([f.mode == F.SWING for f in ctl.feet])
        starts = np.diff(np.array(modes).astype(int), axis=0).clip(0).sum()
        return ctl.feet[0].p[0] - ctl.feet[1].p[0], starts

    assert stand(F.CALM)[0] < 0.13
    gap, steps = stand(F.WIDE)
    assert gap > 0.8 * 0.17 * 1.6
    assert steps <= 2

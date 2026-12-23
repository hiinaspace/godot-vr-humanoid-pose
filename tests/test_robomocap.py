import numpy as np

from validation.sprint import conventions as C
from validation.sprint import rest as R
from validation.sprint import robomocap as M

NAMES = [
    "Hips", "Spine", "Spine1", "Spine2", "Spine3", "LeftArm", "LeftForeArm", "LeftHand",
    "RightArm", "RightForeArm", "RightHand", "Head", "LeftLeg", "LeftFoot", "RightLeg", "RightFoot",
]  # fmt: skip
PARENTS = [-1, 0, 1, 2, 3, 4, 5, 6, 4, 8, 9, 4, 0, 12, 0, 14]
OFFS = np.array([
    [0, 0, 0], [0, .08, -.03], [0, .08, 0], [0, .08, 0], [0, .08, 0], [.13, .07, 0], [.27, 0, 0],
    [.22, 0, 0], [-.13, .07, 0], [-.27, 0, 0], [-.22, 0, 0], [0, .2, 0], [.08, -.46, 0],
    [0, -.38, 0], [-.08, -.46, 0], [0, -.38, 0],
])  # fmt: skip


def _take(n=1300):
    """A person in T-pose facing dataset +X who slides along +X; world Z-up."""
    up = np.array([np.sqrt(0.5), 0, 0, np.sqrt(0.5)])  # local Y-up -> world Z-up
    turn = np.array([0, 0, np.sqrt(0.5), np.sqrt(0.5)])  # 90 degrees about world Z: faces +X
    q = C.qmul(turn, up)
    p = np.zeros((n, len(NAMES), 3))
    p[:, 0] = [0, 0, 0.92]
    p[:, 0, 0] += np.linspace(0, 1, n)
    for j, k in enumerate(PARENTS):
        if k >= 0:
            p[:, j] = p[:, k] + C.qrotate(q, OFFS[j])
    valid = np.ones(n, bool)
    valid[200] = False
    p[200] = np.nan
    return {
        "joint_names": np.array(NAMES), "parents": np.array(PARENTS), "offsets_m": OFFS,
        "positions_m": p, "quaternions_xyzw": np.broadcast_to(q, (n, len(NAMES), 4)).copy(),
        "valid": valid,
    }  # fmt: skip


def test_convert_axes_rate_and_gap():
    c = M.convert(_take(), "robomocap/p00/D01_001", "D01")
    assert c is not None
    assert c.n_frames == 550  # frames 201..1299, every second one
    g = c.positions
    assert abs(g[0, C.J["head"], 1] - (0.92 + 0.52)) < 1e-9  # Y is up
    walk = g[-1, 0] - g[0, 0]
    assert walk[0] > 0.5 and abs(walk[1]) < 1e-9 and abs(walk[2]) < 1e-9
    fwd = C.qrotate(c.rotations[0, 0], C.FORWARD_REST)
    np.testing.assert_allclose(fwd, [1, 0, 0], atol=1e-9)
    left = g[0, C.J["left_hand"]] - g[0, C.J["right_hand"]]
    np.testing.assert_allclose(left / np.linalg.norm(left), np.cross(C.UP, fwd), atol=1e-9)
    assert R.forearm_probe(c) < 0.01


def test_convert_rejects_short_takes():
    t = _take()
    t["valid"][::400] = False
    assert M.convert(t, "robomocap/p00/D01_001", "D01") is None


def test_standing_ankle_ignores_time_on_the_floor():
    p = np.zeros((100, C.NJ, 3))
    feet = [C.J["left_foot"], C.J["right_foot"]]
    p[:20, C.J["head"], 1], p[:20, feet, 1] = 1.5, 0.07
    p[20:, C.J["head"], 1], p[20:, feet, 1] = 0.7, 0.03
    assert abs(M.standing_ankle(p) - 0.07) < 1e-9

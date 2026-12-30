"""Causal foot controller: commits each foot to planted / swinging / free (Round 5).

Why: with a headset and two controllers the gait phase is not observed, so a regression model
outputs something between "planted" and "swinging": the feet drag. This controller treats the
model's feet as a *suggestion* of where the feet should be and owns the actual foot path:

* PLANTED  the foot does not move at all.
* SWING    one arc from the old plant to a predicted landing point; the landing point keeps being
           updated until touchdown, so the step lands under the moving body.
* FREE     (airborne or low / sitting) the foot follows the model through a dead-band filter and is
           never forced flat on the floor, only kept above it.

One stateful object, one ``step`` per 60 Hz model frame, plain floats, no look-ahead. The offline
evaluation loops over the same ``step`` the live sidecar calls; there is no second implementation.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from validation.sprint import conventions as C
from validation.sprint import rest as R

J = C.J
LEGS = (("left_knee", "left_foot"), ("right_knee", "right_foot"))
ARMS = (
    ("left_shoulder", "left_elbow", "left_hand"),
    ("right_shoulder", "right_elbow", "right_hand"),
)
PLANTED, SWING, FREE = 0, 1, 2
FWD = (0.0, 0.0, 1.0)  # pelvis-local forward
STAND, LOW, AIR = 0, 1, 2


@dataclass
class FeetConfig:
    dt: float = 1.0 / C.FPS
    contact_tau: float = 0.05  # s, smoothing of p(contact)
    contact_on: float = 0.5
    contact_off: float = 0.25
    err_lift: float = 0.12  # m, needed with "contact off" before a step starts
    err_slow: float = 0.25  # m, step trigger when the body is slow ...
    err_fast: float = 0.35  # ... and at err_fast_speed
    err_fast_speed: float = 1.0
    reach: float = 1.02  # of leg length: a plant further away must step (see heel_rise)
    reach_hard: float = 1.14  # ... and here it steps even if the other foot is in the air
    min_stance: float = 0.03  # s the other foot must have been planted before this one lifts
    double_swing_speed: float = 2.2  # m/s, above this both feet may be off the ground
    swing_base: float = 0.20
    swing_per_m: float = 0.25
    swing_max: float = 0.45
    lead: float = 0.7  # landing point is led by lead * (time left + half the expected stance) * v
    stance_time: float = 0.35
    lift_base: float = 0.03
    lift_per_m: float = 0.10
    lift_max: float = 0.12
    air_rise: float = 1.0  # m/s of the head, with both contacts off: a jump
    air_max: float = 0.8  # s
    air_contact: float = 0.35
    low_enter: float = 0.60  # head height / standing head height
    low_exit: float = 0.66
    low_hips: float = 0.45  # hips height / leg length
    low_walk: float = 0.35  # m/s, travelling faster than this while crouched still takes steps
    low_floor: float = 0.40  # head height below which it never does (crawling, lying)
    low_dead: float = 0.08  # m dead-band while sitting
    free_tau: float = 0.12
    settle_tau: float = 0.08  # s, plant height settles onto the floor
    vel_tau: float = 0.10
    ankle_max: float = 0.07  # m, highest accepted plant height (ankle joint, floor error, heels)
    ankle_rise: float = 0.03  # m/s, how fast the plant height may creep up to the model's feet
    swing_vmax: float = 5.0  # m/s peak foot speed, stretches the swing when the step is long
    # Step when the capture point leaves the feet (ROUNDS.md Round 6). 0 = the trigger above only.
    xcom_margin: float = 0.06  # m the capture point may lie outside the line between the ankles
    xcom_time: float = 0.32  # s of current velocity: sqrt(leg length / g)
    min_step: float = 0.20  # m, never start a shorter step for balance (no shuffling)
    phase_gain: float = 0.5  # m, how much p(contact) counts when choosing the foot that steps
    upright: float = 0.85  # head height / standing: below it ROUND5's step triggers stay
    ankle_rest: float = 0.055  # m, planted ankle height while upright (0 = creep after the model)
    # Round 10. Needs the model's foot headings; without them the feet have no direction.
    direction: bool = True  # hold a planted foot's direction and keep the shoes apart
    swing_ref: float = 1.0  # m/s, above this a swing gets shorter by sqrt(speed / swing_ref)
    turn_out: float = 50.0  # degrees outward of the hips where a planted foot must step ...
    turn_in: float = 40.0  # ... and inward (recorded people: 99 % within -36..46)
    land_out: float = 30.0  # a foot lands at most this far outward ...
    land_in: float = 10.0  # ... and inward of the hips
    shoe_gap: float = 0.105  # m between the centre lines of two shoes 8.5 cm wide (0 = off)
    commit: float = 1.0  # part of the swing after which its landing point stays (1 = never)
    # Round 12: stand as wide as a person. Fractions of the standing head height.
    stance: float = 0.0  # a foot that lands while slow keeps this far from the other, sideways
    settle: float = 0.0  # standing still closer than this part of ``stance``: one step out
    settle_time: float = 0.35  # s of rest before that step
    settle_min: float = 0.04  # m, and only if the foot has this far to go
    stance_slow: float = 0.30  # m/s, up to here the full width ...
    stance_fast: float = 0.80  # ... and from here none
    stance_off: float = 0.12  # m, never this much further out than the model's foot
    min_go: float = 0.0  # m, no step shorter than this unless the leg or the turn needs it
    push_rate: float = 2.0  # m/s, how fast a swinging foot may be moved aside


# The controller of Round 5, which S saw in the mirror on 2026-12-24.
ROUND5: dict[str, Any] = dict(
    xcom_margin=0.0,
    phase_gain=0.0,
    ankle_rest=0.0,
    err_lift=0.15,
    err_slow=0.20,
    err_fast=0.30,
    reach=1.10,
    min_stance=0.10,
)
# Swing time until Round 10, which S found skittish.
QUICK: dict[str, Any] = dict(swing_base=0.20, swing_per_m=0.25, swing_max=0.45, swing_ref=1.0)
# About the pace of recorded steps. Misses 3 % more real steps in walking, but S prefers it.
CALM: dict[str, Any] = dict(swing_base=0.28, swing_per_m=0.6, swing_max=0.75, swing_ref=0.3)
# Round 13: stands as wide as a person and takes shorter steps for balance.
WIDE: dict[str, Any] = CALM | dict(
    stance=0.17, settle=0.8, stance_fast=0.5, min_step=0.12, min_go=0.08
)
BEFORE: dict[str, Any] = dict(direction=False)  # as S saw it on 2026-12-29
LIVE: dict[str, dict] = {"": CALM, "wide": WIDE, "quick": {}, "before": BEFORE}  # VRHP_FEET
SHOE_BACK, SHOE_FRONT = -0.0275, 0.1375  # m along the shoe's centre line from the ankle


@dataclass
class _Foot:
    mode: int = PLANTED
    p: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    start: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    t: float = 0.0  # time in the current mode
    dur: float = 0.3
    contact: float = 1.0
    follow: bool = False
    pole: list | None = None
    yaw: float | None = None  # heading of the shoe, world, radians (0 = +z, left positive)
    yaw0: float = 0.0  # ... at the start of the swing
    goal: tuple | list | None = None  # (x, z) where the swing lands
    push: float = 0.0  # m the swinging foot is moved outward to clear the other shoe


def wrap(a):
    return math.remainder(a, 2.0 * math.pi)


def _point_line(px, pz, a, b):
    dx, dz = b[0] - a[0], b[1] - a[1]
    u = ((px - a[0]) * dx + (pz - a[1]) * dz) / max(dx * dx + dz * dz, 1e-12)
    u = min(1.0, max(0.0, u))
    return math.hypot(px - a[0] - u * dx, pz - a[1] - u * dz)


def shoe_line(x, z, yaw):
    s, c = math.sin(yaw), math.cos(yaw)
    return (x + SHOE_BACK * s, z + SHOE_BACK * c), (x + SHOE_FRONT * s, z + SHOE_FRONT * c)


def shoe_distance(a, b):
    """Between the centre lines of two shoes seen from above; 0 when they cross."""

    def side(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    (p, q), (r, t) = a, b
    if side(p, q, r) * side(p, q, t) < 0 and side(r, t, p) * side(r, t, q) < 0:
        return 0.0
    return min(
        _point_line(*a[0], *b),
        _point_line(*a[1], *b),
        _point_line(*b[0], *a),
        _point_line(*b[1], *a),
    )


def _smooth(u):
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


class FootController:
    def __init__(self, cfg: FeetConfig | None = None):
        self.cfg = cfg or FeetConfig()
        # S found standing up and sitting down good as they were, and the new trigger made more
        # false swings there (ROUNDS.md Round 6).
        old = {k: v for k, v in ROUND5.items() if k != "ankle_rest"} | QUICK
        self.bent = replace(self.cfg, **old) if self.cfg.xcom_margin else self.cfg
        self.now = self.cfg
        self.reset()

    def reset(self):
        self.plan: list | None = None
        self.feet = [_Foot(), _Foot()]
        self.body = STAND
        self.prev: tuple[list, float] | None = None
        self.vel = [0.0, 0.0, 0.0]
        self.head_v = 0.0
        self.air_t = 0.0
        self.ankle = 0.0
        self.apart, self.left, self.rest_t = 0.0, (1.0, 0.0), 0.0

    # --- body mode -----------------------------------------------------------------------
    def _body_mode(self, head_y, hips_y, floor, stand, leg):
        c, f = self.cfg, self.feet
        h = (head_y - floor) / stand
        off = max(f[0].contact, f[1].contact) < c.air_contact
        if self.body == AIR:
            self.air_t += c.dt
            if off and self.air_t < c.air_max:
                return AIR
        elif off and h > 0.75 and self.head_v > c.air_rise:
            self.air_t = 0.0
            return AIR
        v = math.hypot(self.vel[0], self.vel[2])
        if h > c.low_floor and v > c.low_walk * (1.0 if self.body == LOW else 0.7):
            return STAND
        if self.body == LOW:
            return LOW if h < c.low_exit else STAND
        return LOW if h < c.low_enter or hips_y - floor < c.low_hips * leg else STAND

    # --- one frame -----------------------------------------------------------------------
    def targets(self, feet, hips, head, contact, floor, stand, leg, yaws=None):
        """feet: two [x,y,z] model feet; returns two displayed feet. Lists of floats.

        yaws: headings of the hips and the two model feet; the shown ones end up in feet[k].yaw."""
        c = self.cfg
        if not c.direction:
            yaws = None
        if yaws is not None:
            for k, ft in enumerate(self.feet):
                if ft.yaw is None:
                    ft.yaw = yaws[1 + k]
        dt = c.dt
        if self.prev is None:
            mid = [0.5 * (hips[i] + head[i]) for i in range(3)]
            self.prev = (mid if c.xcom_margin else list(hips), head[1])
            for k in (0, 1):
                self.feet[k].p = list(feet[k])
                self.feet[k].contact = contact[k]
                self.feet[k].t = 1.0
        if c.xcom_margin:  # the body's middle; the head half of it is measured, not inferred
            hips_only, hips = hips, [0.5 * (hips[i] + head[i]) for i in range(3)]
        else:
            hips_only = hips
        last_hips, last_head = self.prev
        a = dt / (dt + c.vel_tau)
        for i in range(3):
            self.vel[i] += a * ((hips[i] - last_hips[i]) / dt - self.vel[i])
        self.head_v += a * ((head[1] - last_head) / dt - self.head_v)
        self.prev = (list(hips), head[1])
        com, hips = hips, hips_only
        a = dt / (dt + c.contact_tau)
        for k in (0, 1):
            self.feet[k].contact += a * (contact[k] - self.feet[k].contact)
        self.body = self._body_mode(head[1], hips[1], floor, stand, leg)
        speed = math.hypot(self.vel[0], self.vel[2])
        low = min(feet[0][1], feet[1][1]) - floor
        self.ankle = min(max(min(low, self.ankle + c.ankle_rise * dt), 0.0), c.ankle_max)
        if c.ankle_rest and head[1] - floor >= c.upright * stand:
            self.ankle = c.ankle_rest
        gy = floor + self.ankle
        if head[1] - floor < c.upright * stand:
            c = self.bent
        self.now = c
        self.apart = 0.0  # m the feet should be apart now
        if yaws is not None and c.stance and head[1] - floor >= c.upright * stand:
            fast = (speed - c.stance_slow) / (c.stance_fast - c.stance_slow)
            self.apart = c.stance * stand * (1.0 - min(1.0, max(0.0, fast)))
            self.left = (math.cos(yaws[0]), -math.sin(yaws[0]))
        self.rest_t = self.rest_t + dt if speed < 0.5 * c.stance_slow else 0.0

        want = [0.0, 0.0]
        for k in (0, 1):
            ft, m = self.feet[k], feet[k]
            ft.t += dt
            if self.body != STAND:
                if ft.mode != FREE:
                    ft.mode, ft.t, ft.follow = FREE, 0.0, self.body == AIR
                continue
            if ft.mode == FREE:  # back on the feet: plant where the foot is, or step down
                if ft.p[1] > gy + 0.03:
                    self._swing(ft, feet[k], speed, k)
                else:
                    ft.mode, ft.t = PLANTED, 0.0
            if ft.mode == PLANTED:
                at = self._apart(m[0], m[2], m, k) if self.apart else (m[0], m[2])
                e = math.hypot(at[0] - ft.p[0], at[1] - ft.p[2])
                s = min(1.0, speed / c.err_fast_speed)
                lim = c.err_slow + s * (c.err_fast - c.err_slow)
                d = math.dist(hips, ft.p)
                if e > lim or (ft.contact < c.contact_off and e > c.err_lift):
                    want[k] = e / lim
                if want[k] and c.min_go:
                    g = self._landing(m, 0.3, k)
                    if math.hypot(g[0] - ft.p[0], g[1] - ft.p[2]) < c.min_go:
                        want[k] = 0.0
                if d > c.reach * leg and e > max(0.03, c.min_go):
                    want[k] = max(want[k], 1.0) + (d / leg - c.reach) * 20.0
                if yaws is not None:
                    out = math.degrees(wrap(ft.yaw - yaws[0])) * (1.0 if k == 0 else -1.0)
                    if out > c.turn_out or -out > c.turn_in:
                        want[k] = max(want[k], 1.0)
        if self.plan is not None and self.body == STAND and self.plan[0][2] is not None:
            self._planned(want)
        elif c.xcom_margin and self.body == STAND and not any(want):
            self._balance(want, feet, com)
        if self.body == STAND and not any(want):
            self._settle(want, feet)
        for k in sorted((0, 1), key=lambda i: -want[i]):
            if want[k] <= 0:
                continue
            other = self.feet[1 - k]
            ok = other.mode == PLANTED and other.t >= c.min_stance
            far = math.dist(hips, self.feet[k].p) > c.reach_hard * leg
            timed = self.plan is not None and self.plan[k][2] is not None
            if ok or far or speed > c.double_swing_speed or timed:
                self._swing(self.feet[k], feet[k], speed, k)

        out = []
        for k in (0, 1):
            ft, m = self.feet[k], feet[k]
            if ft.mode == PLANTED:
                ft.p[1] += (gy - ft.p[1]) * dt / (dt + c.settle_tau)
            elif ft.mode == SWING:
                u = min(1.0, ft.t / ft.dur)
                if ft.goal is None or u <= self.cfg.commit:
                    ft.goal = self._landing(m, ft.dur - min(ft.t, ft.dur), k)
                g = ft.goal
                w = _smooth(u)
                d = math.hypot(g[0] - ft.start[0], g[1] - ft.start[2])
                lift = min(c.lift_max, c.lift_base + c.lift_per_m * d)
                ft.p[0] = ft.start[0] + w * (g[0] - ft.start[0])
                ft.p[2] = ft.start[2] + w * (g[1] - ft.start[2])
                base = ft.start[1] + w * (gy - ft.start[1])
                ft.p[1] = max(base + lift * 4.0 * u * (1.0 - u), gy)
                if yaws is not None:
                    goal = self._heading(yaws, k)
                    ft.yaw = ft.yaw0 + w * wrap(goal - ft.yaw0)
                    self._keep_clear(ft, k, yaws[0], dt)
                if u >= 1.0:
                    ft.mode, ft.t = PLANTED, 0.0
            else:
                self._free(ft, m, dt)
                ft.p[1] = max(ft.p[1], gy)
                if yaws is not None:
                    ft.yaw += dt / (dt + c.free_tau) * wrap(yaws[1 + k] - ft.yaw)
            out.append(list(ft.p))
        return out

    def _heading(self, yaws, k):
        """Where a landing foot points: like the model's, within a person's range of the hips."""
        s = 1.0 if k == 0 else -1.0
        out = math.degrees(wrap(yaws[1 + k] - yaws[0])) * s
        out = min(self.cfg.land_out, max(-self.cfg.land_in, out))
        return yaws[0] + s * math.radians(out)

    def _keep_clear(self, ft, k, hips_yaw, dt):
        """Moves a swinging foot outward just far enough that the shoes do not touch."""
        c, o = self.cfg, self.feet[1 - k]
        if not c.shoe_gap or o.yaw is None:
            return
        s = 1.0 if k == 0 else -1.0
        sx, sz = s * math.cos(hips_yaw), -s * math.sin(hips_yaw)
        other, need = shoe_line(o.p[0], o.p[2], o.yaw), 0.0
        for _ in range(40):  # 1 cm at a time: the shoes may pass each other, so no shortcut
            x, z = ft.p[0] + need * sx, ft.p[2] + need * sz
            if shoe_distance(shoe_line(x, z, ft.yaw), other) >= c.shoe_gap:
                break
            need += 0.01
        step = c.push_rate * dt
        ft.push += max(-step, min(step, need - ft.push))
        ft.p[0] += ft.push * sx
        ft.p[2] += ft.push * sz

    def _balance(self, want, feet, com):
        """Ask for a step when the capture point lies outside the line between the planted feet."""
        c, (a, b) = self.cfg, self.feet
        if a.mode != PLANTED or b.mode != PLANTED:
            return
        x, z = com[0] + c.xcom_time * self.vel[0], com[2] + c.xcom_time * self.vel[2]
        dx, dz = b.p[0] - a.p[0], b.p[2] - a.p[2]
        u = ((x - a.p[0]) * dx + (z - a.p[2]) * dz) / max(dx * dx + dz * dz, 1e-9)
        u = min(1.0, max(0.0, u))
        out = math.hypot(x - a.p[0] - u * dx, z - a.p[2] - u * dz)
        if out <= c.xcom_margin:
            return
        gain = []
        for i, (ft, m) in enumerate(zip(self.feet, feet, strict=True)):
            g = self._landing(m, 0.3, i)
            gain.append(math.hypot(g[0] - ft.p[0], g[1] - ft.p[2]))
        lead = c.phase_gain * (
            b.contact - a.contact
        )  # the foot the model has in the air goes first
        k = 0 if gain[0] + lead >= gain[1] else 1
        if gain[k] > c.min_step:
            want[k] = out / c.xcom_margin

    def _settle(self, want, feet):
        """At rest with the feet too close: ask the foot that has further to go for a step out."""
        c, (a, b) = self.cfg, self.feet
        if not (c.settle and self.apart) or self.rest_t < c.settle_time:
            return
        if min(a.t, b.t) < c.settle_time or a.mode != PLANTED or b.mode != PLANTED:
            return
        gap = (a.p[0] - b.p[0]) * self.left[0] + (a.p[2] - b.p[2]) * self.left[1]
        if gap >= c.settle * self.apart:
            return
        far = []
        for k, ft in enumerate(self.feet):
            g = self._landing(feet[k], 0.3, k)
            far.append(math.hypot(g[0] - ft.p[0], g[1] - ft.p[2]))
        k = 0 if far[0] >= far[1] else 1
        if far[k] > c.settle_min:
            want[k] = 0.5

    def _apart(self, x, z, m, k):
        """Moves a landing point outward until it is ``apart`` from the other foot."""
        o, s = self.feet[1 - k], 1.0 if k == 0 else -1.0
        sx, sz = s * self.left[0], s * self.left[1]
        need = self.apart - ((x - o.p[0]) * sx + (z - o.p[2]) * sz)
        room = self.cfg.stance_off - ((x - m[0]) * sx + (z - m[2]) * sz)
        need = min(need, room)
        return (x + need * sx, z + need * sz) if need > 0 else (x, z)

    def _planned(self, want):
        """Steps from ``plan``: per foot (x, z, seconds until it lands). The plan alone lifts feet.

        Entries may also be (None, None, None): no news, the rules above and ``_landing`` apply."""
        c, plan = self.cfg, self.plan or []
        for k, ft in enumerate(self.feet):
            x, z, left = plan[k]
            if ft.mode != PLANTED:
                continue
            d = math.hypot(x - ft.p[0], z - ft.p[2])
            dur = min(c.swing_max, c.swing_base + c.swing_per_m * d)
            want[k] = 1.0 if d > 0.05 and left <= dur else 0.0

    def _swing(self, ft, m, speed, k):
        c = self.now
        g = self._landing(m, 0.3, k)
        d = math.hypot(g[0] - ft.p[0], g[1] - ft.p[2])
        ft.mode, ft.t, ft.start = SWING, 0.0, list(ft.p)
        ft.push = 0.0
        ft.goal = None
        if ft.yaw is not None:
            ft.yaw0 = ft.yaw
        ft.dur = min(c.swing_max, c.swing_base + c.swing_per_m * d)
        if speed > c.swing_ref:
            ft.dur = max(0.18, ft.dur / (speed / c.swing_ref) ** 0.5)
        ft.dur = max(ft.dur, 1.875 * d / c.swing_vmax)
        if self.plan is not None and self.plan[k][2] is not None and self.plan[k][2] < 5.0:
            ft.dur = max(self.plan[k][2], 0.12)

    def _landing(self, m, left, k):
        c = self.cfg
        if self.plan is not None and self.plan[k][0] is not None:
            return self.plan[k][:2]
        t = c.lead * (left + 0.5 * c.stance_time)
        x, z = m[0] + t * self.vel[0], m[2] + t * self.vel[2]
        return self._apart(x, z, m, k) if self.apart else (x, z)

    def _free(self, ft, m, dt):
        c = self.cfg
        if self.body == AIR:
            a = dt / (dt + 0.03)
        else:
            e = math.dist(m, ft.p)
            if e > c.low_dead:
                ft.follow = True
            elif e < 0.02:
                ft.follow = False
            a = dt / (dt + c.free_tau) if ft.follow else 0.0
        for i in range(3):
            ft.p[i] += a * (m[i] - ft.p[i])


POLE_CONF_M = 0.10
POLE_RATE = math.radians(8.0)  # per 60 Hz frame
FOLD_RATE = 0.05  # m per 60 Hz frame
FOLD = 0.40  # of leg length: closest the foot gets to the hip
HEEL = 0.985  # of leg length, where the heel starts to lift
SOFT = 0.03  # of leg length: the last bit of reach is compressed, so the knee never snaps straight


def soft_reach(dist, full):
    """Smoothly saturate the hip-foot distance just below the full leg length."""
    top, s = 0.998 * full, SOFT * full
    return dist if dist < top - s else top - s * math.exp(-(dist - (top - s)) / s)


def clear_hip(hip, target, full, fwd):
    """A knee folds only so far: (x, z) offset that slides a too-close foot out to FOLD away.

    Outward from the hip, forward when the foot is right below it. No such map is continuous
    everywhere, so BodyPost limits how fast the offset may change (FOLD_RATE)."""
    need = FOLD * full
    d = [target[i] - hip[i] for i in range(3)]
    gap = need * need - (d[0] ** 2 + d[1] ** 2 + d[2] ** 2)
    n = math.hypot(fwd[0], fwd[2])
    if gap <= 0.0 or n < 1e-3:
        return (0.0, 0.0)
    f = (d[0] + 0.05 * fwd[0] / n, d[2] + 0.05 * fwd[2] / n)
    n = math.hypot(*f)
    f = (f[0] / n, f[1] / n) if n > 1e-6 else (fwd[0], fwd[2])
    b = d[0] * f[0] + d[2] * f[1]
    s = -b + math.sqrt(b * b + gap)
    return (s * f[0], s * f[1])


def heel_rise(hip, target, full):
    """A trailing foot beyond reach lifts its ankle in place (heel off) instead of being dragged."""
    lim = HEEL * full
    h2 = (target[0] - hip[0]) ** 2 + (target[2] - hip[2]) ** 2
    dy = hip[1] - target[1]
    fade = 1.0 - _smooth(min(1.0, max(0.0, (math.sqrt(h2) / lim - 0.55) / 0.25)))
    if h2 + dy * dy <= lim * lim or dy <= 0.0 or fade <= 0.0:
        return target
    lift = hip[1] - math.sqrt(lim * lim - h2) - target[1]
    return [target[0], target[1] + fade * lift, target[2]]


def _perp(v, a):
    s = v[0] * a[0] + v[1] * a[1] + v[2] * a[2]
    q = [v[i] - s * a[i] for i in range(3)]
    n = math.sqrt(q[0] ** 2 + q[1] ** 2 + q[2] ** 2)
    return ([x / n for x in q] if n > 1e-9 else [0.0, 0.0, 0.0]), n


def solve_leg(
    hip, knee, target, l1, l2, prev_pole, fwd, conf=POLE_CONF_M, soft=True, rate=POLE_RATE
):
    """Two-bone solve on plain lists: new knee, new foot, bend direction.

    The model's knee direction means nothing while its leg is almost straight, so it fades to the
    pelvis-forward direction there, and the bend plane turns at most POLE_RATE per frame.
    """
    d = [target[i] - hip[i] for i in range(3)]
    dist = math.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2)
    a = [x / max(dist, 1e-9) for x in d]
    dist = soft_reach(dist, l1 + l2) if soft else min(dist, l1 + l2 - 1e-4)
    dist = max(dist, abs(l1 - l2) + 1e-4)
    x = (l1 * l1 - l2 * l2 + dist * dist) / (2.0 * dist)
    h = math.sqrt(max(l1 * l1 - x * x, 0.0))
    v, n = _perp([knee[i] - hip[i] for i in range(3)], a)
    f, _ = _perp(fwd, a)
    c = min(1.0, n / conf) ** 2
    v, n = _perp([c * v[i] + (1.0 - c) * f[i] for i in range(3)], a)
    if n < 1e-3:
        v = f
    if prev_pole is not None:
        p, n = _perp(prev_pole, a)
        if n > 1e-3:
            cr = [p[1] * v[2] - p[2] * v[1], p[2] * v[0] - p[0] * v[2], p[0] * v[1] - p[1] * v[0]]
            ang = math.atan2(
                sum(cr[i] * a[i] for i in range(3)), sum(p[i] * v[i] for i in range(3))
            )
            ang = max(-rate, min(rate, ang))
            q = [a[1] * p[2] - a[2] * p[1], a[2] * p[0] - a[0] * p[2], a[0] * p[1] - a[1] * p[0]]
            v = [math.cos(ang) * p[i] + math.sin(ang) * q[i] for i in range(3)]
    nk = [hip[i] + a[i] * x + v[i] * h for i in range(3)]
    nf = [hip[i] + a[i] * dist for i in range(3)]
    return nk, nf, v


class BodyPost:
    """Feet (FootController + leg solve) and hands (arms re-solved onto the trackers), one frame.

    ``tick`` advances all state and must run once per 60 Hz model frame. ``solve`` only places the
    limbs for a shifted body, so any number of headset frames may be drawn between ticks.
    """

    def __init__(self, lengths, stand_head, floor=0.0, cfg: FeetConfig | None = None):
        if cfg is None:
            cfg = FeetConfig(**LIVE[os.environ.get("VRHP_FEET", "")])
        self.ctl = FootController(cfg)
        self.lengths = [float(x) for x in lengths]
        self.leg = min(self.lengths[J[k]] + self.lengths[J[f]] for k, f in LEGS)
        self.stand, self.floor = float(stand_head), float(floor)
        self.reset()

    def reset(self):
        self.ctl.reset()
        self.target: list = []
        self.elbow: list = [None, None]
        self.slide = [(0.0, 0.0), (0.0, 0.0)]

    def tick(self, pos, contact, fwd, hands=None, valid=(True, True), yaws=None):
        """Same arguments and result as ``solve``, plus the two contact outputs and the headings of
        the model's hips and feet (``headings``)."""
        feet = [pos[J[f]] for _, f in LEGS]
        self.target = self.ctl.targets(
            feet, pos[J["hips"]], pos[J["head"]], contact, self.floor, self.stand, self.leg, yaws
        )
        return self._place(pos, fwd, hands, valid, True)

    def solve(self, pos, fwd, hands=None, valid=(True, True)):
        """pos [14][3] (list of lists) world joints, fwd: pelvis forward, hands [2][3] trackers.
        Returns {joint: (new parent position, new position)} for the moved joints."""
        return self._place(pos, fwd, hands, valid, False)

    def _place(self, pos, fwd, hands, valid, commit):
        rate = POLE_RATE if commit else 0.0
        hips, L, out = pos[J["hips"]], self.lengths, {}
        for k, (kn, fn) in enumerate(LEGS):
            ft, a, b = self.ctl.feet[k], J[kn], J[fn]
            goal = self.target[k]
            if commit:
                s, w = self.slide[k], clear_hip(hips, goal, L[a] + L[b], fwd)
                e = math.hypot(w[0] - s[0], w[1] - s[1])
                q = min(1.0, FOLD_RATE / e) if e > 1e-9 else 1.0
                self.slide[k] = (s[0] + q * (w[0] - s[0]), s[1] + q * (w[1] - s[1]))
            goal = [goal[0] + self.slide[k][0], goal[1], goal[2] + self.slide[k][1]]
            goal = heel_rise(hips, goal, L[a] + L[b])
            nk, nf, pole = solve_leg(hips, pos[a], goal, L[a], L[b], ft.pole, fwd, rate=rate)
            if commit:
                ft.pole = pole
                if ft.mode == FREE:
                    ft.p = list(nf)
            out[a], out[b] = (hips, nk), (nk, nf)
        if hands is not None:
            for k, names in enumerate(ARMS):
                s, a, b = (J[n] for n in names)
                if not valid[k]:
                    if commit:
                        self.elbow[k] = None
                    continue
                ref = self.elbow[k] or [pos[a][i] - pos[s][i] for i in range(3)]
                ne, nh, pole = solve_leg(
                    pos[s], pos[a], hands[k], L[a], L[b], self.elbow[k], ref, 0.04, False, rate
                )
                if commit:
                    self.elbow[k] = pole
                out[a], out[b] = (pos[s], ne), (ne, nh)
        return out


def aim(rot, joint, parent_pos, new_pos):
    """Smallest rotation of a world rotation matrix that points its incoming bone at new_pos."""
    b = [new_pos[i] - parent_pos[i] for i in range(3)]
    n = math.sqrt(sum(x * x for x in b))
    b = np.array([x / n for x in b])
    a = rot @ R.REST_DIRS[joint]
    a = a / np.linalg.norm(a)
    c = float(a @ b)
    if c < -0.999999:  # opposite: any perpendicular axis
        q = np.cross(a, [1.0, 0.0, 0.0] if abs(a[0]) < 0.9 else [0.0, 1.0, 0.0])
        q /= np.linalg.norm(q)
        return (2.0 * np.outer(q, q) - np.eye(3)) @ rot
    v = np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])
    k = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return (np.eye(3) + k + k @ k / (1.0 + c)) @ rot


def _quat(m):
    from validation.sprint.runtime import rotmat_to_quat

    return rotmat_to_quat(m)


def headings(rots):
    """World rotations [NJ,3,3] -> headings of the hips and the two feet."""
    return [math.atan2(rots[j][0, 2], rots[j][2, 2]) for j in (J["hips"], *(J[f] for _, f in LEGS))]


def turn_foot(rot, joint, yaw):
    """Turn a foot about its shin until it points along yaw; the shin itself does not move.

    Fades out as the shin gets close to lying down, where a heading about it means nothing."""
    a = rot @ R.REST_DIRS[joint]
    a = a / np.linalg.norm(a)
    w = _smooth(min(1.0, max(0.0, (abs(a[1]) - 0.35) / 0.3)))
    if w <= 0.0:
        return rot
    z = rot[:, 2]
    s = float(a @ z)  # the part of z along the shin stays
    q = z - s * a
    n = math.sqrt(max(1.0 - s * s, 1e-9))
    q, r = q / n, np.cross(a, q / n)
    best, ang = 1e9, 0.0
    for _ in range(3):  # correct the turn until the heading fits
        v = s * a + n * (math.cos(ang) * q + math.sin(ang) * r)
        e = wrap(yaw - math.atan2(v[0], v[2]))
        if abs(e) >= best:
            break
        best = abs(e)
        ang += e * (1.0 if a[1] > 0 else -1.0)
    ang *= w
    c, t = math.cos(ang), math.sin(ang)
    k = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    return (np.eye(3) + t * k + (1.0 - c) * k @ k) @ rot


def run_clip(
    local,
    root,
    lengths,
    contact,
    floor,
    stand_head,
    cfg=None,
    hands=None,
    valid=None,
    trace=None,
    plan=None,
    turn=False,
):
    """Offline driver: the live per-frame code in a loop. Returns new local rotations [T,NJ,4].

    turn: also turn the foot joints to the shown headings (positions are the same without)."""
    glob = C.global_rotations(local).copy()
    pos = R.fk(local, root, lengths)
    bp = BodyPost(lengths, stand_head, floor, cfg)
    P, ct = pos.tolist(), contact.tolist()
    fw = C.qrotate(glob[:, J["hips"]], np.array(FWD)).tolist()
    H = hands.tolist() if hands is not None else None
    par, new = {}, {}
    shown: list = []
    mats = {j: C.qrotate(glob[:, j], np.array(FWD)) for j in (J["hips"], *(J[f] for _, f in LEGS))}
    hd = np.stack([np.arctan2(m[:, 0], m[:, 2]) for m in mats.values()], 1).tolist()
    for t in range(len(P)):
        ok = valid[t] if valid is not None else (1, 1)
        if plan is not None:
            bp.ctl.plan = plan[t]
        res = bp.tick(P[t], ct[t], fw[t], H[t] if H else None, ok, hd[t])
        shown.append([f.yaw for f in bp.ctl.feet])
        for j, (a, b) in res.items():
            par.setdefault(j, np.full((len(P), 3), np.nan))[t] = a
            new.setdefault(j, np.full((len(P), 3), np.nan))[t] = b
        if trace is not None:
            trace.append((bp.ctl.body, bp.ctl.feet[0].mode, bp.ctl.feet[1].mode))
    for j in new:
        d = new[j] - par[j]
        ok = np.isfinite(d[:, 0])
        cur = C.qrotate(glob[ok, j], R.REST_DIRS[j])
        d = d[ok] / np.linalg.norm(d[ok], axis=-1, keepdims=True)
        glob[ok, j] = C.qnorm(C.qmul(R.min_rot(cur, d), glob[ok, j]))
    if turn and shown and shown[0][0] is not None:
        for k, (_, f) in enumerate(LEGS):
            for t in range(len(P)):
                m = turn_foot(
                    np.stack([C.qrotate(glob[t, J[f]], e) for e in np.eye(3)], 1), J[f], shown[t][k]
                )
                glob[t, J[f]] = _quat(m)
    return C.local_rotations(glob)

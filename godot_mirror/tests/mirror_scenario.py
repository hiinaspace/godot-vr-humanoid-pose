"""Stand a recorded person in front of the mirror, through a real OpenXR session (xrprobe scenario).

MIRROR_BODY names the JSON from validation/scripts/make_mirror_body.py. Everything is
judged from poses the app reports, against the recording and the controllers, not the app's maths.
"""

import json
import math
import os
import time


def sub(a, b):
    return [x - y for x, y in zip(a, b, strict=False)]


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))] if v else float("nan")


def run(s):
    data = json.load(open(os.environ["MIRROR_BODY"]))
    names = data["joints"]
    frames, truth = data["frames"], data["truth"]

    def pose(f):
        s.body.head(f["head"][:3], f["head"][3:])
        s.body.place(0, f["left"][:3], f["left"][3:])
        s.body.place(1, f["right"][:3], f["right"][3:])

    # 1. Arms down first: nothing may be measured yet.
    down = json.loads(json.dumps(data["tpose"]))
    for side, x in (("left", -0.25), ("right", 0.25)):
        down[side][:3] = [x, 0.8, 0.0]
    pose(down)
    up = s.wait_for(lambda: "arms" in s.state.one("report")["status"], 40)
    s.check("asks for the T-pose", up, status=s.state.one("report")["status"])
    s.body.hold(2.5)
    r = s.state.one("report")
    s.check("arms down is not measured", r["height"] == 0 and not r["joints"], status=r["status"])
    s.check(
        "runtime shows the head we sent",
        math.dist(r["head"]["origin"], data["tpose"]["head"][:3]) < 0.02,
        got=r["head"]["origin"],
        sent=data["tpose"]["head"][:3],
    )

    # 2. T-pose.
    pose(data["tpose"])
    got = s.wait_for(lambda: s.state.one("report")["joints"], 6)
    r = s.state.one("report")
    s.check(
        "T-pose measured within 1.5 cm",
        bool(got) and abs(r["height"] - data["height_m"]) < 0.015,
        got=r["height"],
        true=data["height_m"],
    )
    if not got:
        return
    s.body.hold(0.7)
    s.state.call("snapshot", "tpose.png")

    # 3. Move into the clip, then play it in real time.
    def blend(t):
        k = min(1.0, t / 1.2)
        f = {}
        for part in ("head", "left", "right"):
            a, b = data["tpose"][part], frames[0][part]
            if sum(x * y for x, y in zip(a[3:], b[3:], strict=False)) < 0:
                b = b[:3] + [-x for x in b[3:]]
            f[part] = [x + (y - x) * k for x, y in zip(a, b, strict=False)]
            n = math.sqrt(sum(x * x for x in f[part][3:]))
            f[part][3:] = [x / n for x in f[part][3:]]
        pose(f)

    s.body.hold(1.3, blend)
    seen = []
    start = time.monotonic()
    shots = [len(frames) * (k + 1) // 5 for k in range(4)]
    before = s.state.one("report")["frames"]

    def play(t):
        pose(frames[min(len(frames) - 1, int(t * 60))])
        if len(seen) * 0.05 < t:
            seen.append((time.monotonic() - start, s.state.one("report")))

    for shot, until in enumerate([*shots, len(frames)]):
        first = time.monotonic() - start
        s.body.hold(until / 60 - first, lambda t, first=first: play(first + t), hz=90)
        if shot < len(shots):
            at = json.dumps(until)
            s.state.call("snapshot", f"play-{at}.png")
            s.state.call("snapshot", f"side-{at}.png", [2.4, 1.3, 2.2], [0.0, 0.95, 1.2], 55.0)
            start += time.monotonic() - start - until / 60  # the clip waits for the camera
    after = s.state.one("report")

    # 4. Judge. The delay between sending a pose and seeing it is found, not assumed.
    def errors(delay, joints):
        out = []
        for t, r in seen:
            i = int((t - delay) * 60)
            if 60 <= i < len(truth) and r["joints"]:
                out += [math.dist(r["joints"][j], truth[i][names.index(j)]) for j in joints]
        return out

    hands = ["left_hand", "right_hand"]
    delay = min((k / 60 for k in range(15)), key=lambda d: pct(errors(d, hands), 0.5))

    def mean(v):
        return 100 * sum(v) / max(1, len(v))

    upper = ["chest", "spine", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow"]
    lower = ["hips", "left_knee", "right_knee", "left_foot", "right_foot"]
    s.event(
        "measured",
        clip=data["clip"],
        delay_ms=delay * 1000,
        upper_cm=mean(errors(delay, upper)),
        lower_cm=mean(errors(delay, lower)),
        head_cm=mean(errors(delay, ["head"])),
        hands_cm=mean(errors(delay, hands)),
        samples=len(seen),
    )
    limit = float(os.environ.get("MIRROR_UPPER_CM", "12"))
    s.check(
        "upper body near the recording",
        mean(errors(delay, upper)) < limit,
        cm=mean(errors(delay, upper)),
    )
    s.check(
        "head near the recording",
        mean(errors(delay, ["head"])) < 8,
        cm=mean(errors(delay, ["head"])),
    )

    ok = [r for _, r in seen if r["joints"]]
    s.check("body stays visible", len(ok) == len(seen), shown=len(ok), of=len(seen))
    for side in ("left", "right"):
        gap = [math.dist(r[f"first_person_{side}_palm"], r[side]["origin"]) for r in ok]
        s.check(
            f"{side} hand is at the {side} controller",
            pct(gap, 0.95) < 0.06,
            p95_cm=100 * pct(gap, 0.95),
        )
    # A mirror keeps left on the left and swaps depth.
    worst = 0.0
    for r in ok:
        n, o = r["room"]["basis"][2], r["room"]["origin"]
        for side in ("left_palm", "right_palm", "left_shoe"):
            p, m = r["first_person_" + side], r["mirrored"][side]
            d = sum(a * b for a, b in zip(sub(p, o), n, strict=False))
            worst = max(worst, math.dist(m, [a - 2 * d * b for a, b in zip(p, n, strict=False)]))
    s.check("mirror image is a true reflection", worst < 0.005, worst_cm=100 * worst)
    wrong = 0
    for r in ok:
        j = r["joints"]
        across = sub(j["left_shoulder"], j["right_shoulder"])
        fwd = [across[2] * -1, 0, across[0]]  # left x up, pointing out of the chest
        for side in ("left", "right"):
            hip, knee, foot = j["hips"], j[side + "_knee"], j[side + "_foot"]
            leg = sub(foot, hip)
            k = sum(a * b for a, b in zip(sub(knee, hip), leg, strict=False)) / max(
                1e-6, sum(a * a for a in leg)
            )
            bend = sub(knee, [h + k * v for h, v in zip(hip, leg, strict=False)])
            size = math.sqrt(sum(a * a for a in fwd)) or 1
            wrong += sum(a * b for a, b in zip(bend, fwd, strict=False)) / size < -0.08
    s.check("knees do not bend backwards", wrong <= 0.02 * 2 * len(ok), bad=wrong, of=2 * len(ok))

    # Balance: feet under the body, not out in front of it.
    def ahead(j):
        across = sub(j["left_shoulder"], j["right_shoulder"])
        fwd = [-across[2], 0, across[0]]
        size = math.sqrt(sum(a * a for a in fwd)) or 1
        mid = [(a + b) / 2 for a, b in zip(j["left_foot"], j["right_foot"], strict=False)]
        return 100 * sum(a * b for a, b in zip(sub(mid, j["hips"]), fwd, strict=False)) / size

    lean = []
    for t, r in seen:
        i = int((t - delay) * 60)
        if 60 <= i < len(truth) and r["joints"]:
            lean.append((ahead(r["joints"]), ahead(dict(zip(names, truth[i], strict=False)))))
    shown, real = (sum(v) / max(1, len(lean)) for v in zip(*lean, strict=False))
    s.check("feet stay under the hips", abs(shown - real) < 12, ahead_cm=shown, recorded_cm=real)
    rt = s.state.one("round_trip_ms")
    sent = after["frames"]["sent"] - before["sent"]
    s.event(
        "speed",
        round_trip_p50=pct(rt, 0.5),
        round_trip_p99=pct(rt, 0.99),
        sent=sent,
        frames=after["frames"],
        fps=s.state.one("fps"),
    )
    s.check("no estimate errors", after["frames"]["errors"] == 0, frames=after["frames"])
    soles = [100 * r[f"{side}_sole_m"] for r in ok for side in ("left", "right")]
    s.check("shoes do not sink into the floor", pct(soles, 0.01) > -1.0, p1_cm=pct(soles, 0.01))

    # 5. What a real session does: a controller drops out, the headset comes off, recentering.
    def shown():
        return bool(s.state.one("report")["joints"])

    hand = s.body.hand(0)
    hand.bools["active"] = False
    pose(frames[-1])
    gone = s.wait_for(lambda: not shown(), 3)
    s.check("a lost controller hides the body", gone, status=s.state.one("report")["status"])
    hand.bools["active"] = True
    pose(frames[-1])
    s.check("the body returns with the controller", s.wait_for(shown, 3))
    s.state.call("worn", False)
    s.check("headset off hides the body", s.wait_for(lambda: not shown(), 3))
    idle = s.state.one("report")["frames"]["sent"]
    s.body.hold(0.5)
    sent = s.state.one("report")["frames"]["sent"] - idle
    s.check("headset off asks the model nothing", sent == 0, sent=sent)
    s.state.call("worn", True)
    s.check("headset on brings it back", s.wait_for(shown, 3))
    height = s.state.one("report")["height"]
    s.state.call("recenter")
    back = s.wait_for(shown, 3)
    r = s.state.one("report")
    gap = math.dist(r["room"]["origin"][::2], r["head"]["origin"][::2])
    kept = r["height"] == height
    s.check("recentering moves the mirror", back and kept and abs(gap - 1.4) < 0.05, gap_m=gap)
    s.state.request("capture", tag="end", expect={"world": True})

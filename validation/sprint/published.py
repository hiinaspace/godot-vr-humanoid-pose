"""AvatarPoser as published, on raw CMU recordings: how far is our error from the literature's, and
how much of that is the test protocol? (ROUNDS.md Round 7)

    uv run python -m validation.sprint.published build                 # data for both splits
    uv run python -m validation.sprint.published train --data paper --seed 0
    uv run python -m validation.sprint.published score --data paper --ckpt AP.pt [--ours RUN ...]

Network, inputs, losses, optimiser and metric follow Jiang et al., ECCV 2022 and its code
(github.com/eth-siplab/AvatarPoser at 0f97cb2, MIT, (c) 2022 ETH Sensing, Interaction & Perception
Lab). Its published weights are not used. AMASS and SMPL need a signed-up account, so three things
differ: CMU only (the paper adds BMLrub and HDM05); our 14 joints instead of SMPL's 22; and in raw
CMU the wrist follows the forearm. Like the paper's code, everybody gets ONE average body.
The arm IK that the paper runs after the network is left out (its ablation: little effect on the
mean). The official loader pairs a 41-frame window with the pose of frame 40; here they align.

Splits: ``paper`` = the clip lists in the official repo (random clips, so the same people are in
train and test; those lists overlap our own test people, so models trained on it are never scored on
our test set). ``person`` = our split; nobody in the evaluation set is in training.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from validation.sprint import conventions as C
from validation.sprint import rest as R
from validation.sprint import splits as S
from validation.sprint import train as T

LIT = S.REPO / ".cache/sprint/lit"
LISTS = Path.home() / "code/ik-pose-research/AvatarPoser/data_split/CMU"
J = C.J
HEAD_UP = np.array([0.0, 0.08, 0.02])  # our head tracker sits here from the head joint, world axes
TRACKED = [J["head"], J["left_hand"], J["right_hand"]]
W = 40
# SMPL's 22 joints have 3 at the hips, 3 along the spine, 2 collars and 2 toes; ours count for them
AS_22 = np.ones(C.NJ)
AS_22[[J["hips"], J["chest"], J["left_foot"], J["right_foot"]]] = [3, 4, 2, 2]
AS_22[J["spine"]] = 2


# --- data --------------------------------------------------------------------------------------


def paper_ids(phase: str) -> list[str]:
    have = {p.stem: p for p in S.CMU_DIR.rglob("*.parquet")}
    out = []
    for line in (LISTS / f"{phase}_split.txt").read_text().split():
        stem = Path(line).stem.replace("_poses", "")
        if stem in have:
            out.append(f"cmu/{have[stem].parent.name.split('=', 1)[1]}/{stem}")
    return out


def _prep(cid: str):
    clip = C.load_clip(S.clip_path(cid))
    if clip.n_frames < 6:
        return None
    return cid, R.canonical_local(clip), clip.positions, clip.rotations[:, TRACKED]


def build(args) -> None:
    doc = S.load_splits()["cmu"]["clips"]
    sets = {
        ("paper", "train"): paper_ids("train"),
        ("paper", "val"): paper_ids("test"),
        ("person", "train"): doc["train"],
        ("person", "val"): doc["val"],
    }
    want = sorted({c for v in sets.values() for c in v})
    with ProcessPoolExecutor(args.workers) as ex:
        clips = {r[0]: r[1:] for r in ex.map(_prep, want, chunksize=16) if r}
    # one body for everybody: the mean over the person-split training clips
    mean = np.mean([R.bone_lengths(clips[c][1]) for c in doc["train"] if c in clips], 0)
    np.save(LIT / "mean_lengths.npy", mean)
    one = lambda a, b: mean[J[a]] + mean[J[b]]  # noqa: E731
    height = mean[J["head"]] + mean[J["chest"]] + mean[J["spine"]] + C.FOOT_HEIGHT_M
    height = C.HEIGHT_FROM_CHAIN["cmu"] * (height + one("left_knee", "left_foot"))
    calib = np.array([height, one("left_elbow", "left_hand"), 0.35], np.float32)
    for (split, phase), ids in sets.items():
        ids = [c for c in ids if c in clips]
        out = LIT / split
        out.mkdir(parents=True, exist_ok=True)
        inp, rot, pos = [], [], []
        for c in ids:
            loc, p0, q = clips[c]
            p = R.fk(loc, p0[:, 0], mean)
            x = np.ones((len(p), C.INPUT_DIM), np.float32)
            for k, j in enumerate(TRACKED):
                x[:, 7 * k : 7 * k + 3] = p[:, j] + (HEAD_UP if k == 0 else 0.0)
                x[:, 7 * k + 3 : 7 * k + 7] = q[:, k]
            inp.append(x)
            rot.append(T.sixd(T.qmat(torch.from_numpy(loc))).numpy().astype(np.float32))
            pos.append(p.astype(np.float32))
        n = np.array([len(x) for x in inp])
        np.savez(
            out / f"{phase}_table.npz",
            ids=np.array(ids),
            ds=np.zeros(len(ids), int),
            calib=np.tile(calib, (len(ids), 1)),
            lengths=np.tile(mean.astype(np.float32), (len(ids), 1)),
            start=np.concatenate([[0], np.cumsum(n)[:-1]]),
            length=n,
        )
        for k, v in (("inp", inp), ("rot6", rot), ("pos", pos)):
            np.save(out / f"{phase}_{k}.npy", np.concatenate(v))
        print(split, phase, len(ids), "clips", f"{n.sum() / 3600:.0f} min")


# --- network -----------------------------------------------------------------------------------


class AvatarPoser(nn.Module):
    """The official network with our joint count: 54 numbers a frame, 40 frames, last token out."""

    canon = (
        False  # not in the paper: input and root relative to the head's current place and heading
    )

    def __init__(self, dim=256):
        super().__init__()
        self.linear_embedding = nn.Linear(54, dim)
        self.transformer_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(dim, nhead=8, batch_first=True),
            num_layers=3,
            enable_nested_tensor=False,
        )
        self.stabilizer = nn.Sequential(nn.Linear(dim, 256), nn.ReLU(), nn.Linear(256, 6))
        self.joint_rotation_decoder = nn.Sequential(
            nn.Linear(dim, 256), nn.ReLU(), nn.Linear(256, 6 * (C.NJ - 1))
        )

    def forward(self, x):
        x = self.transformer_encoder(self.linear_embedding(x))[:, -1]
        return torch.cat([self.stabilizer(x), self.joint_rotation_decoder(x)], -1).reshape(
            len(x), C.NJ, 6
        )


def features(inp: torch.Tensor) -> torch.Tensor:
    """Tracker stream [T,24] -> [T,54]: 6D rotations, their change, positions, their change.
    World frame, head joint instead of tracker, no scaling, all as in the official prepare_data.py.
    The first frame has no change yet (the official code drops it)."""
    m = T.qmat(torch.stack([inp[:, 3:7], inp[:, 10:14], inp[:, 17:21]], 1))
    p = torch.stack([inp[:, 0:3], inp[:, 7:10], inp[:, 14:17]], 1).clone()
    p[:, 0] -= torch.tensor(HEAD_UP, dtype=p.dtype, device=p.device)
    dm = torch.eye(3, device=p.device, dtype=p.dtype).expand_as(m).clone()
    dm[1:] = m[:-1].transpose(-1, -2) @ m[1:]
    dp = torch.zeros_like(p)
    dp[1:] = p[1:] - p[:-1]
    return torch.cat([q.flatten(1) for q in (T.sixd(m), T.sixd(dm), p, dp)], -1)


def turn_wrists(x, quats, on, gen):
    """The drifting random hand rotation our own training uses (train.wrist_aug), on windows
    [B,W,54] whose hand quaternions (one frame longer) are ``quats`` [B,W+1,8].
    Only where ``on``."""
    b, w = x.shape[:2]
    turn = T.wrist_aug(b, w + 1, x.device, gen)
    turn = torch.where(on[:, None, None, None, None], turn, torch.eye(3, device=x.device))
    m = T.qmat(quats.reshape(b, w + 1, 2, 4)) @ turn
    x = x.clone()
    x[..., 6:18] = T.sixd(m[:, 1:]).flatten(2)
    x[..., 24:36] = T.sixd(m[:, :-1].transpose(-1, -2) @ m[:, 1:]).flatten(2)
    return x


def canonical(x):
    """Windows [B,W,54] seen from the last frame's head (its x, z, heading); also that turn."""
    b, w = x.shape[:2]
    m = T.sixd2mat(x[..., :18].reshape(b, w, 3, 6))
    f, u = m[:, -1, 0, :, 2], m[:, -1, 0, :, 1]  # heading as in train.make_feats_stream
    tilt = (1 - f[:, [0, 2]].norm(dim=-1, keepdim=True) / 0.5).clamp(0, 1)
    d = f[:, [0, 2]] - tilt * torch.sign(f[:, 1:2]) * u[:, [0, 2]]
    th = torch.atan2(d[:, 0], d[:, 1])
    c, s, o, z = th.cos(), th.sin(), torch.ones_like(th), torch.zeros_like(th)
    q = torch.stack([c, z, -s, z, o, z, s, z, c], -1).reshape(b, 3, 3)
    p, dp = x[..., 36:45].reshape(b, w, 3, 3), x[..., 45:54].reshape(b, w, 3, 3)
    at = p[:, -1:, :1] * torch.tensor([1.0, 0.0, 1.0], device=x.device)
    turn = lambda v: torch.einsum("bij,bwkj->bwki", q, v).flatten(2)  # noqa: E731
    r = T.sixd(q[:, None, None] @ m).flatten(2)
    return torch.cat([r, x[..., 18:36], turn(p - at), turn(dp)], -1), q


def turn_root(r6, q):
    """[B,NJ,6] with the root (global) rotation turned by q."""
    return torch.cat([T.sixd(q @ T.sixd2mat(r6[:, 0]))[:, None], r6[:, 1:]], 1)


def load_net(ckpt, dev) -> AvatarPoser:
    ck = torch.load(ckpt, map_location=dev)
    model = AvatarPoser().to(dev).eval()
    model.load_state_dict(ck["model"])
    model.canon = ck["args"].get("canon", False)
    return model


def smooth(r6: np.ndarray, min_hz=3.0, beta=0.5) -> np.ndarray:
    """Causal One-Euro filter on [T,NJ,6], per joint. The network alone shakes 2 to 3 times as much
    as people do; this brings it to our level for about 0.1 cm."""
    alpha = lambda hz: 1 / (1 + C.FPS / (2 * np.pi * hz))  # noqa: E731
    y, speed = r6.copy(), 0.0
    for t in range(1, len(y)):
        v = C.FPS * np.linalg.norm(r6[t] - y[t - 1], axis=-1, keepdims=True)
        speed = speed + alpha(1.0) * (v - speed)
        y[t] = y[t - 1] + alpha(min_hz + beta * speed) * (r6[t] - y[t - 1])
    return y


@torch.no_grad()
def export(args) -> None:
    """Rewrite cached takes (feet_eval npz files) with this network's pose, for the foot scorer."""
    model = load_net(args.ckpt, args.dev)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "CACHEDIR.TAG").write_text("Signature: 8a477f597d28d172789f06886806bc55\n")
    for f in sorted(args.raw.glob("*.npz")):
        z = dict(np.load(f))
        r, _ = predict(model, z["inputs"].astype(np.float32), z["lengths"], args.dev)
        r = torch.from_numpy(smooth(r.cpu().numpy())).float()
        head = torch.from_numpy(z["inputs"][:, :3]).float() - torch.tensor(HEAD_UP).float()
        p = place(r, head, torch.as_tensor(z["lengths"]).float()[None])
        z["rot"], z["root"] = T.mat2quat(T.sixd2mat(r)).numpy(), p[:, 0].numpy()
        z["contact"] = np.ones_like(
            z["contact"]
        )  # it predicts none; the controller then uses speed
        np.savez(args.out / f.name, **z)


def place(rot6, head, lengths):
    """World joints with the head joint where the headset says it is."""
    b = len(rot6)
    p = T.fk_torch(rot6[:, None], rot6.new_zeros(b, 1, 3), lengths.expand(b, -1))[:, 0]
    return p + (head - p[:, J["head"]])[:, None]


def feats_of(inp, start, length, dev):
    return torch.cat(
        [
            features(torch.from_numpy(inp[a : a + n]).to(dev))
            for a, n in zip(start, length, strict=True)
        ]
    )


def load(split, phase):
    d = LIT / split if split != "mix" else T.DATA
    names = [phase] if split != "mix" else [phase, f"robo_{phase}"]
    t = T.load_tables(names, d)
    a = {
        k: np.concatenate([np.load(d / f"{n}_{k}.npy") for n in names])
        for k in ("inp", "rot6", "pos")
    }
    return t, a


def subset(t, ok, frac, seed, spread):
    """Clips of a random share of the people; ``spread``: as many frames, from everyone."""
    rng = np.random.default_rng(100 + seed)
    who = np.array([i.split("/")[1] for i in t["ids"][ok]])
    people = np.unique(who)
    keep = rng.choice(people, max(1, round(frac * len(people))), replace=False)
    out = ok[np.isin(who, keep)]
    if spread:
        frames, order = t["length"][out].sum(), rng.permutation(ok)
        out = np.sort(order[: 1 + np.searchsorted(np.cumsum(t["length"][order]), frames)])
    n = len({t["ids"][i].split("/")[1] for i in out})
    print(f"subset: {n} of {len(people)} people, {len(out)} clips, {t['length'][out].sum()} frames")
    return out


def train(args) -> None:
    dev = "cuda"
    torch.manual_seed(args.seed)
    t, a = load(args.data, "train")
    x = feats_of(a["inp"], t["start"], t["length"], dev)
    r6 = torch.from_numpy(a["rot6"]).to(dev)
    lengths = torch.from_numpy(t["lengths"]).float().to(dev)
    ok = np.where(t["length"] > W + 1)[0]
    if args.people < 1:
        ok = subset(t, ok, args.people, args.seed, args.spread)
    start, n = (torch.from_numpy(t[k][ok].astype(np.int64)).to(dev) for k in ("start", "length"))
    clip = torch.from_numpy(ok).to(dev)
    if (
        args.data == "mix"
    ):  # frame shares of our own training: 35 % Xsens, 35 % CMU, 30 % floor takes
        share = np.array([0.35, 0.35, 0.30])[t["src"][ok]]
        frames = np.array([t["length"][ok][t["src"][ok] == s].sum() for s in range(3)])
        weight = torch.from_numpy(share * t["length"][ok] / frames[t["src"][ok]]).to(dev)
    else:  # the official loader draws a clip, then a window: short clips count as much as long ones
        weight = torch.ones(len(ok), device=dev, dtype=torch.float64)
    model = AvatarPoser().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    sched = torch.optim.lr_scheduler.StepLR(opt, 20000, 0.5)
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    tag = ("_wa" if args.wrist_aug else "") + ("_canon" if args.canon else "")
    if args.people < 1:
        tag += f"_{'c' if args.spread else 'p'}{round(100 * args.people)}"
    out = LIT / f"ap_{args.data}{tag}_s{args.seed}.pt"
    if args.wrist_aug:
        hands = torch.from_numpy(a["inp"][:, [10, 11, 12, 13, 17, 18, 19, 20]]).to(dev)
        cmu = torch.from_numpy(t["src"][ok] == 0).to(dev)
        long_span = torch.arange(-W, 1, device=dev)
    t0 = time.time()
    span = torch.arange(1 - W, 1, device=dev)
    for step in range(1, args.steps + 1):
        c = torch.multinomial(weight, 256, True, generator=gen)
        end = (
            W
            + (torch.rand(256, device=dev, generator=gen, dtype=torch.float64) * (n[c] - W)).long()
        )
        i = start[c] + end
        xb = x[i[:, None] + span]
        if args.wrist_aug:  # CMU's hand rotation is the forearm's and gives the elbow away
            xb = turn_wrists(xb, hands[i[:, None] + long_span], cmu[c], gen)
        g6, ln = r6[i], lengths[clip[c]]
        if args.canon:
            xb, q = canonical(xb)
            g6 = turn_root(g6, q)
        with torch.autocast("cuda", torch.bfloat16):
            p6 = model(xb)
        p6 = p6.float()
        zero = p6.new_zeros(256, 1, 3)
        dj = T.fk_torch(p6[:, None], zero, ln) - T.fk_torch(g6[:, None], zero, ln)
        rot = (p6 - g6).abs()
        loss = 0.02 * rot[:, 0].mean() + rot[:, 1:].mean() + dj.abs().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 10000 == 0 or step == args.steps:
            torch.save(dict(model=model.state_dict(), step=step, args=vars(args)), out)
            print(
                f"step {step} loss {loss.item():.4f} {step / (time.time() - t0):.0f} it/s",
                flush=True,
            )


# --- scoring -----------------------------------------------------------------------------------


@torch.no_grad()
def predict(model, inp, lengths, dev):
    """[T,NJ,6] local rotations (root global), [T,NJ,3] joints. The first frame fills the window."""
    x = features(torch.from_numpy(inp).to(dev))
    pad = x[:1].expand(W - 1, -1)
    win = torch.cat([pad, x]).unfold(0, W, 1).transpose(1, 2)
    q = None
    if model.canon:
        win, q = canonical(win)
    r = torch.cat([model(w) for w in win.split(2048)]).float()
    if q is not None:
        r = turn_root(r, q.transpose(-1, -2))
    head = torch.from_numpy(inp[:, :3]).to(dev) - torch.tensor(HEAD_UP, device=dev).float()
    return r, place(r, head, torch.as_tensor(lengths, device=dev).float()[None])


def geodesic(a6, b6):
    m = T.sixd2mat(a6).transpose(-1, -2) @ T.sixd2mat(b6)
    c = (m.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2
    return torch.rad2deg(torch.arccos(c.clamp(-1, 1)))


def metrics(r, p, r_gt, p_gt):
    e = 100 * (p - p_gt).norm(dim=-1)
    v = 100 * 60 * ((p[1:] - p[:-1]) - (p_gt[1:] - p_gt[:-1])).norm(dim=-1)
    w = torch.tensor(AS_22 / AS_22.sum(), device=p.device).float()
    return [
        (e @ w).mean().item(),
        e.mean().item(),
        e[:, C.UPPER_IDX].mean().item(),
        e[:, C.LOWER_IDX].mean().item(),
        geodesic(r[:, 1:], r_gt[:, 1:]).mean().item(),
        (v @ w).mean().item(),
        float(len(p)),
    ]


COLS = ("as22", "all14", "upper6", "lower5", "MPJRE", "MPJVE")


def score(args) -> None:
    dev = args.dev
    t, a = load(args.data, "val")
    res = {}
    model: Any
    who = [("ap", c) for c in args.ckpt] + [("ours", c) for c in args.ours]
    for kind, ck in who:
        if kind == "ap":
            model = load_net(ck, dev)
        else:
            model = T.ModelPredictor.load(T.RUNS / ck / "last.pt", dev=dev)
        rows = []
        for c, (s, n) in enumerate(zip(t["start"], t["length"], strict=True)):
            inp, ln = a["inp"][s : s + n], t["lengths"][c]
            if kind == "ap":
                r, p = predict(model, inp, ln, dev)
            else:
                from validation.sprint import oracle as O

                q = model.predict_clip_meta(  # ty:ignore[call-non-callable]
                    inp, O.Calib(*map(float, t["calib"][c])), {"dataset": "cmu"}
                )
                r = T.sixd(T.qmat(torch.from_numpy(q.rotations))).float().to(dev)
                p = torch.from_numpy(R.fk(q.rotations, q.root_pos, ln)).float().to(dev)
            g = (torch.from_numpy(a[k][s : s + n]).to(dev) for k in ("rot6", "pos"))
            rows.append(metrics(r, p, *g))
        m = np.array(rows)
        f = m[:, -1] / m[:, -1].sum()
        name = f"{args.data}:{Path(ck).stem}"
        res[name] = dict(
            clip_mean=dict(zip(COLS, m[:, :6].mean(0), strict=True)),
            frame_mean=dict(zip(COLS, f @ m[:, :6], strict=True)),
            clips=len(m),
        )
        print(
            f"{name:26s} clip mean ",
            " ".join(f"{k} {v:6.2f}" for k, v in res[name]["clip_mean"].items()),
        )
        print(
            f"{'':26s} frame mean",
            " ".join(f"{k} {v:6.2f}" for k, v in res[name]["frame_mean"].items()),
            flush=True,
        )
    if args.json:
        old = json.loads(args.json.read_text()) if args.json.exists() else {}
        args.json.write_text(json.dumps(old | res, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--workers", type=int, default=2)
    b = sub.add_parser("train")
    b.add_argument("--data", choices=("paper", "person", "mix"), required=True)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--steps", type=int, default=100000)
    b.add_argument("--wrist-aug", action="store_true")
    b.add_argument("--canon", action="store_true")
    b.add_argument("--people", type=float, default=1.0, help="train on this share of the people")
    b.add_argument("--spread", action="store_true", help="as much footage, but from everyone")
    b = sub.add_parser("export")
    b.add_argument("--ckpt", type=Path, required=True)
    b.add_argument("--raw", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--dev", default="cuda")
    b = sub.add_parser("score")
    b.add_argument("--data", choices=("paper", "person"), required=True)
    b.add_argument("--ckpt", nargs="*", default=[])
    b.add_argument("--ours", nargs="*", default=[])
    b.add_argument("--json", type=Path)
    b.add_argument("--dev", default="cuda")
    a = ap.parse_args()
    LIT.mkdir(parents=True, exist_ok=True)
    {"build": build, "train": train, "score": score, "export": export}[a.cmd](a)


if __name__ == "__main__":
    main()

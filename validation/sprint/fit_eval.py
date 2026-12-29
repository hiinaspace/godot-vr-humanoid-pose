"""Raw pose error (no foot controller) of any run on held-out people, by what the clip shows.

    uv run python -m validation.sprint.fit_eval --ours r7_b0 r7_b1 --ap CHECKPOINT.pt

``cmu_fit.json`` holds one label per CMU clip, made by a vision model from contact sheets:
``typical`` for a headset, ``active`` (possible but vigorous), ``unlikely`` (swimming, climbing
frames, flips) or ``broken``. A third of the CMU validation footage is ``unlikely`` and held 62 % of
all leg error, so the plain average mostly measured motions nobody does in VR. Copied recordings are
counted once.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from validation.sprint import conventions as C
from validation.sprint import oracle as O
from validation.sprint import published as P
from validation.sprint import rest as R
from validation.sprint import train as T

FIT = Path(__file__).with_name("cmu_fit.json")
GROUPS = ("typical", "active", "unlikely", "broken", "xsens", "robo")


def group(cid: str, src: int, fit: dict) -> str | None:
    if str(cid).endswith("_mirror"):
        return None
    if src:
        return ("", "xsens", "robo")[src]
    f = fit["clips"].get(str(cid))
    return None if f is None or f.get("copy_of") else f["fit"]


@torch.no_grad()
def errors(kind: str, ck: str, dev="cuda") -> dict[str, list]:
    fit = json.loads(FIT.read_text())
    if kind == "ap":
        net = P.AvatarPoser().to(dev).eval()
        net.load_state_dict(torch.load(ck, map_location=dev)["model"])
    else:
        ours = T.ModelPredictor.load(T.RUNS / ck / "last.pt", dev=dev)
    out = defaultdict(list)
    for name in ("val", "robo_val"):
        t = np.load(T.DATA / f"{name}_table.npz")
        inp, pos = (np.load(T.DATA / f"{name}_{k}.npy", mmap_mode="r") for k in ("inp", "pos"))
        for c, (s, n) in enumerate(zip(t["start"], t["length"], strict=True)):
            src = 2 if name == "robo_val" else int(t["ds"][c])
            g = group(t["ids"][c], src, fit)
            if g is None or n < 10:
                continue
            x, ln = np.array(inp[s : s + n]), t["lengths"][c]
            if kind == "ap":
                p = P.predict(net, x, ln, dev)[1].cpu().numpy()
            else:
                cal = O.Calib(*map(float, t["calib"][c]))
                q = ours.predict_clip_meta(x, cal, {"dataset": ("cmu", "xsens", "xsens")[src]})
                p = R.fk(q.rotations, q.root_pos, ln)
            e = 100 * np.linalg.norm(p - pos[s : s + n], axis=-1)
            v = np.linalg.norm(np.diff(p[:, C.LOWER_IDX], n=3, axis=0), axis=-1).mean() * 60**3
            w = np.linalg.norm(np.diff(pos[s : s + n][:, C.LOWER_IDX], n=3, axis=0), axis=-1)
            row = (n, e[:, C.UPPER_IDX].mean(), e[:, C.LOWER_IDX].mean(), v, w.mean() * 60**3)
            out[g].append((str(t["ids"][c]), *map(float, row)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ours", nargs="*", default=[])
    ap.add_argument("--ap", nargs="*", default=[])
    ap.add_argument("--dev", default="cuda")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    res = json.loads(a.json.read_text()) if a.json and a.json.exists() else {}
    print("legs / upper body cm, time-weighted; (leg jerk over true)")
    print(f"{'run':18s}" + "".join(f"{g:>24s}" for g in GROUPS))
    for kind, ck in [("ours", r) for r in a.ours] + [("ap", r) for r in a.ap]:
        name = Path(ck).stem
        res[name] = errors(kind, ck, a.dev)
        cells = []
        for g in GROUPS:
            m = np.array([r[1:] for r in res[name].get(g, [])])
            if not len(m):
                cells.append(f"{'-':>24s}")
                continue
            up, lo, j, jt = (m[:, 0] / m[:, 0].sum()) @ m[:, 1:]
            cells.append(f"{lo:10.1f} /{up:4.1f} ({j / jt:4.2f})")
        print(f"{name:18s}" + "".join(f"{c:>24s}" for c in cells), flush=True)
    if a.json:
        a.json.write_text(json.dumps(res))


if __name__ == "__main__":
    main()

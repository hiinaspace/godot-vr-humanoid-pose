# ruff: noqa: E501, E701, E702, E741
"""contact sheets: python sheets.py OUT LIST.json ; LIST = [{id,clip_id,window?}]
Each clip is a row: 9 evenly spaced poses, 2 'most extreme' poses, a top-down path."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from validation.sprint import conventions as C
from validation.sprint import splits as S

J = C.J
W, H = 172, 210
NP = 9
PER = 5
L = (214, 90, 20)
R = (20, 95, 200)
M = (50, 50, 50)
BON = [(j, C.PARENT[j]) for j in range(1, 14)]


def col(j):
    n = C.JOINTS[j]
    return L if n.startswith("left") else R if n.startswith("right") else M


def font(s):
    try:
        return ImageFont.load_default(size=s)
    except TypeError:
        return ImageFont.load_default()


def pose(p, floor, yaw, title, edge=None):
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)
    c = p[0].copy()
    q = p - np.array([c[0], 0, c[2]])
    ca, sa = np.cos(yaw), np.sin(yaw)
    x = q[:, 0] * ca - q[:, 2] * sa
    z = q[:, 0] * sa + q[:, 2] * ca
    y = q[:, 1] - floor
    s = 88.0
    X = W / 2 + x * s
    Y = H - 28 - y * s + z * s * 0.18
    top = Y.min()
    if top < 16:
        Y = Y - (top - 16)
    else:
        pass
    g = H - 28 - (min(top, 16) - 16)
    if g < H:
        d.line([(0, g), (W, g)], fill=(170, 170, 170), width=2)
    # height ticks every 0.5 m
    for k in range(1, 5):
        yy = g - k * 0.5 * s
        if 0 < yy < H:
            d.line([(0, yy), (5, yy)], fill=(170, 170, 170))
    for f in ("left_foot", "right_foot", "hips"):  # drop shadow
        i = J[f]
        gy = g + z[i] * s * 0.18
        d.line([(X[i] - 5, gy), (X[i] + 5, gy)], fill=(205, 205, 205), width=3)
    for j, a in sorted(BON, key=lambda b: z[b[0]]):
        d.line([(X[a], Y[a]), (X[j], Y[j])], fill=col(j), width=4)
    h = J["head"]
    d.ellipse([X[h] - 8, Y[h] - 8, X[h] + 8, Y[h] + 8], outline=M, width=3)
    for f in ("left_hand", "right_hand"):
        i = J[f]
        d.ellipse([X[i] - 4, Y[i] - 4, X[i] + 4, Y[i] + 4], fill=col(i))
    for f in ("left_foot", "right_foot"):
        i = J[f]
        d.rectangle([X[i] - 4, Y[i] - 4, X[i] + 4, Y[i] + 4], fill=col(i))
    d.text((4, 1), title, fill="black", font=font(12))
    if edge:
        d.rectangle([0, 0, W - 1, H - 1], outline=edge, width=2)
    else:
        d.rectangle([0, 0, W - 1, H - 1], outline=(225, 225, 225))
    return im


def row(it):
    c = C.load_clip(S.clip_path(it["clip_id"]))
    g = c.positions
    if it.get("window"):
        a, b = it["window"]
        g = g[a:b]
    n = len(g)
    feet = [J["left_foot"], J["right_foot"]]
    floor = float(np.percentile(c.positions[:, feet, 1], 3))
    sp = np.linalg.norm(np.diff(g, axis=0), axis=-1) * 60
    sp = np.vstack([sp, sp[-1:]]) if n > 1 else np.zeros((1, 14))
    rel = g - g[:, :1]
    med = np.median(rel, 0)
    odd = np.linalg.norm(rel - med, axis=-1).mean(1)
    acr = np.cross(np.array([0, 1.0, 0]), g[0, J["right_shoulder"]] - g[0, J["left_shoulder"]])
    yaw = np.arctan2(acr[0], acr[2])
    im = Image.new("RGB", (W * (NP + 3), H + 22), "white")
    d = ImageDraw.Draw(im)
    hd = g[:, J["head"], 1] - floor
    ft = g[:, feet, 1] - floor
    stats = f"{n / 60:.0f}s | head height {np.percentile(hd, 2):.2f}..{np.percentile(hd, 98):.2f} m | hips {np.percentile(g[:, 0, 1] - floor, 2):.2f}..{np.percentile(g[:, 0, 1] - floor, 98):.2f} | both feet >15 cm up {100 * np.mean(ft.min(1) > 0.15):.0f}% | fastest joint {sp.max():.0f} m/s | travel {np.linalg.norm(np.ptp(g[:, 0, [0, 2]], axis=0)):.1f} m"
    d.text(
        (4, 3),
        f"[{it['id']}]  {stats}   text: {it.get('desc') or '-'}"[:210],
        fill=(120, 0, 0),
        font=font(14),
    )
    fr = np.linspace(0, n - 1, NP + 2)[1:-1].astype(int)
    y = -yaw + 0.6
    for k, f in enumerate(fr):
        im.paste(pose(g[f], floor, y, f"{f / 60:.1f}s"), (k * W, 22))
    e1 = int(np.argmax(odd))
    e2 = int(np.argmax(sp.max(1)))
    im.paste(pose(g[e1], floor, y, f"ODDEST {e1 / 60:.1f}s", (200, 0, 160)), (NP * W, 22))
    im.paste(pose(g[e2], floor, y, f"FASTEST {e2 / 60:.1f}s", (200, 0, 160)), ((NP + 1) * W, 22))
    t = Image.new("RGB", (W, H), "white")
    dt = ImageDraw.Draw(t)
    p = g[::6, 0][:, [0, 2]]
    mid = (p.max(0) + p.min(0)) / 2
    s = min(60.0, (W - 24) / max(np.ptp(p, axis=0).max(), 0.1))
    q = (p - mid) * s + [W / 2, H / 2]
    for a, b in zip(q[:-1], q[1:], strict=False):
        dt.line([tuple(a), tuple(b)], fill=(90, 90, 90), width=2)
    dt.ellipse([q[0][0] - 4, q[0][1] - 4, q[0][0] + 4, q[0][1] + 4], fill=(0, 150, 0))
    dt.line([(8, H - 10), (8 + s, H - 10)], fill="black", width=2)
    dt.text((8, H - 26), "1 m", fill="black", font=font(12))
    dt.text((4, 1), "path from above", fill="black", font=font(12))
    im.paste(t, ((NP + 2) * W, 22))
    return im


def sheet(a):
    k, its, out = a
    rs = [row(i) for i in its]
    im = Image.new("RGB", (rs[0].width, sum(r.height + 4 for r in rs)), (120, 120, 120))
    y = 0
    for r in rs:
        im.paste(r, (0, y))
        y += r.height + 4
    im = im.resize((im.width * 3 // 4, im.height * 3 // 4), Image.Resampling.LANCZOS)
    im.save(Path(out) / f"s{k:03d}.png")
    return k


if __name__ == "__main__":
    out, lst = sys.argv[1:3]
    Path(out).mkdir(parents=True, exist_ok=True)
    its = json.load(open(lst))
    jobs = [(k, its[i : i + PER], out) for k, i in enumerate(range(0, len(its), PER))]
    with ProcessPoolExecutor(int(sys.argv[3]) if len(sys.argv) > 3 else 2) as ex:
        print(len(list(ex.map(sheet, jobs))), "sheets")

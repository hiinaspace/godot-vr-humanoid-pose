"""Cache the raw model output (rotations, root, contact probability) per clip, so the classical
post-processing can be developed and scored without re-running the network.

    uv run python -m validation.sprint.cache_raw --ckpt CK --sets cmu_val xsens_val --out DIR
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from validation.sprint import conventions as C
from validation.sprint import oracle as O
from validation.sprint import oracle_v2 as O2
from validation.sprint import rest as R
from validation.sprint import splits as S


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--sets", nargs="+", default=["cmu_val", "xsens_val"])
    ap.add_argument("--variant", default="clean", choices=O.VARIANTS)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    from validation.sprint import train

    model = train.ModelPredictor.load(args.ckpt, dev=args.device)
    t0, frames = time.perf_counter(), 0
    for split in args.sets:
        out = args.out / split
        out.mkdir(parents=True, exist_ok=True)
        for cid in S.clip_ids(split):
            clip = C.load_clip(S.clip_path(cid))
            if clip.n_frames < O.MIN_FRAMES:
                continue
            calib, inputs = O.make_calib(clip), O.make_inputs(clip, args.variant)
            pred = model.predict_clip_meta(inputs, calib, {"dataset": clip.dataset})
            np.savez(
                out / (cid.replace("/", "__") + ".npz"),
                rot=pred.rotations.astype(np.float32),
                root=pred.root_pos.astype(np.float32),
                contact=model.last_contact.astype(np.float32),
                inputs=inputs.astype(np.float32),
                lengths=R.bone_lengths(clip.positions),
                floor=np.percentile(clip.positions[:, O2.FEET, 1].min(1), 2),
                height=calib.height_m,
                gt=clip.positions.astype(np.float32),
                activity=str(clip.activity_class),
            )
            frames += clip.n_frames
        print(split, frames, f"{time.perf_counter() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

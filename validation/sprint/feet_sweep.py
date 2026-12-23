"""Try FeetConfig variants on validation clips. Each --v is "name:key=value,key=value"."""

import argparse
from pathlib import Path

from validation.sprint import feet_eval as E

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--sets", nargs="+", default=["cmu_val", "xsens_val"])
    ap.add_argument("--v", nargs="+", required=True)
    ap.add_argument("--every", type=int, default=1)
    a = ap.parse_args()
    m = [("gt", "gt", {}), ("lock", "lock", {})]
    for v in a.v:
        n, _, kv = v.partition(":")
        m.append((n, "ctl", {k: float(x) for k, x in (q.split("=") for q in kv.split(",") if q)}))
    print(E.table(E.evaluate(a.raw, a.sets, m, every=a.every)))

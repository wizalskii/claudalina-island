"""Decode the finished scenery file with two independent readers and compare every placement with the source."""
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "build"))
import dsf  # noqa: E402
import geo  # noqa: E402
import layout  # noqa: E402
from dsfread import DSF  # noqa: E402

M = np.array([geo.RWY_LEN * 0 + 92900.0, 110915.0])      # metres per degree of longitude and latitude here


def parse(text):
    """Objects and polygons of a DSFTool text, with their file names."""
    od, pd, obj, pol = [], [], [], []
    for ln in text.splitlines():
        p = ln.split()
        if not p:
            continue
        if p[0] == "OBJECT_DEF":
            od.append(ln.split(None, 1)[1])
        elif p[0] == "POLYGON_DEF":
            pd.append(ln.split(None, 1)[1])
        elif p[0] in ("OBJECT", "OBJECT_AGL", "OBJECT_MSL"):
            obj.append((p[0], od[int(p[1])], *map(float, p[2:]), *([0.0] if p[0] == "OBJECT" else [])))
        elif p[0] == "BEGIN_POLYGON":
            pol.append((pd[int(p[1])], int(p[2]), []))
        elif p[0] == "BEGIN_WINDING":
            pol[-1][2].append([])
        elif p[0] == "POLYGON_POINT":
            pol[-1][2][-1].append(tuple(map(float, p[1:])))
    return obj, pol


def main(pack, tool, work):
    f = Path(pack) / "Earth nav data" / "+30-120" / "+33-119.dsf"
    back = Path(work) / "decoded.txt"
    subprocess.run([str(Path(tool).resolve()), "--dsf2text", str(f), str(back)], capture_output=True, check=True)
    so, sp = parse(dsf.text())
    do, dp = parse(back.read_text())
    bad = []
    if (len(so), len(sp)) != (len(do), len(dp)):
        bad.append(f"counts differ: {len(so)}/{len(do)} objects, {len(sp)}/{len(dp)} polygons")
    # objects: nearest decoded one of the same file
    worst = 0
    for k, n, x, y, h, z in so:
        c = [(np.hypot((x - o[2]) * M[0], (y - o[3]) * M[1]), abs((h - o[4] + 180) % 360 - 180), abs(z - o[5]), o[0] == k) for o in do if o[1] == n]
        d = min(c)
        worst = max(worst, d[0])
        if d[0] > .03 or d[1] > .1 or d[2] > .02 or not d[3]:
            bad.append(f"{n} at {x},{y}: off by {d}")
    print(f"objects: {len(do)}, worst position error {worst * 100:.1f} cm")
    # polygons: same file, parameter and points in any starting order
    w2, wst = {}, 0
    for n, prm, ws in sp:
        best = None
        for m, q, vs in dp:
            if m != n or q != prm or [len(a) for a in vs] != [len(a) for a in ws]:
                continue
            e = 0
            for a, b in zip(ws, vs):
                a, b = np.array(a), np.array(b)
                d = np.hypot((a[:, None, 0] - b[None, :, 0]) * M[0], (a[:, None, 1] - b[None, :, 1]) * M[1])
                j = d.argmin(1)
                e = max(e, d.min(1).max())
                if a.shape[1] == 4:
                    wst = max(wst, np.abs(a[:, 2:] - b[j][:, 2:]).max())
            best = e if best is None else min(best, e)
        key = "plants" if n.endswith(".for") else n.split("/")[1][:4]
        if best is None or best > .06:
            bad.append(f"polygon {n}: {best}")
        w2[key] = max(w2.get(key, 0), best or 0)
    print("polygons:", len(dp), "| worst corner error in cm:", {k: round(v * 100, 1) for k, v in w2.items()}, f"| worst texture coordinate error {wst:.6f}")
    # second reader: my own decoder sees the same definitions and as many polygons
    d = DSF(f)
    mine = sum(1 for c in d.commands() if c[0] == "poly")
    if mine != len(dp) or sorted(d.objects) != sorted({o[1] for o in do}):
        bad.append(f"own reader disagrees: {mine} polygons, {len(d.objects)} object files")
    pr = dict(d.props)
    if (pr["sim/west"], pr["sim/south"], pr["sim/overlay"]) != ("-119", "33", "1"):
        bad.append("wrong tile properties")
    print("FAIL\n  " + "\n  ".join(bad[:12]) if bad else f"PASS: {len(so)} objects and {len(sp)} polygons match the source")
    return not bad


if __name__ == "__main__":
    sys.exit(0 if main(*sys.argv[1:4]) else 1)

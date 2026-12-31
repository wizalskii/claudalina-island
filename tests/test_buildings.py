"""Compare the finished models with the lidar they were measured from: roof heights and outlines."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "build"))
PX = .25


def heights(obj, e, n, e0, n1, w, h):
    """Highest surface of a model above its floor, on a grid."""
    v, k = [], []
    for ln in open(obj):
        p = ln.split()
        if p and p[0] == "VT":
            v.append([float(a) for a in p[1:4]])
        elif p and p[0] in ("IDX", "IDX10"):
            k += map(int, p[1:])
        elif p and p[0] == "ATTR_LOD" and float(p[1]) > 0:
            break
    v = np.array(v)
    q = np.c_[(v[:, 0] + e - e0) / PX, (n1 - n + v[:, 2]) / PX, v[:, 1]]
    out = np.full((h, w), -9.0)
    for t in q[np.array(k).reshape(-1, 3)]:
        if t[:, 2].max() < 1.8:
            continue
        x0, y0 = np.floor(t[:, :2].min(0)).astype(int)
        x1, y1 = np.ceil(t[:, :2].max(0)).astype(int)
        d = (t[1, 1] - t[2, 1]) * (t[0, 0] - t[2, 0]) + (t[2, 0] - t[1, 0]) * (t[0, 1] - t[2, 1])
        if abs(d) < 1e-4:
            continue
        X, Y = np.meshgrid(np.arange(max(x0, 0), min(x1 + 1, w)) + .5, np.arange(max(y0, 0), min(y1 + 1, h)) + .5)
        a = ((t[1, 1] - t[2, 1]) * (X - t[2, 0]) + (t[2, 0] - t[1, 0]) * (Y - t[2, 1])) / d
        b = ((t[2, 1] - t[0, 1]) * (X - t[2, 0]) + (t[0, 0] - t[2, 0]) * (Y - t[2, 1])) / d
        m = (a >= -.01) & (b >= -.01) & (a + b <= 1.01)
        if m.any():
            z = np.where(m, a * t[0, 2] + b * t[1, 2] + (1 - a - b) * t[2, 2], -9)
            s = (slice(max(y0, 0), max(y0, 0) + z.shape[0]), slice(max(x0, 0), max(x0, 0) + z.shape[1]))
            out[s] = np.maximum(out[s], z)
    return out


def main(pack, lidar):
    a = np.load(lidar, mmap_mode="r")
    M = json.loads((ROOT / "data/measurements.json").read_text())
    bad = []
    for names, e, n, r, floor in ((("terminal", "tower"), 77, -203, 32, M["terminal_ground"]), (("hangar",), 75.5, -311.5, 38, M["hangar_ground"])):
        w = h = int(2 * r / PX)
        e0, n1 = e - r, n + r - (12 if "hangar" in names else 0)
        s = np.array(a[(a[:, 0] > e0) & (a[:, 0] < e0 + 2 * r) & (a[:, 1] < n1) & (a[:, 1] > n1 - 2 * r)])
        s = s[(s[:, 3] != 7) & (s[:, 3] != 2)]
        x, y, z = ((s[:, 0] - e0) / PX).astype(int), ((n1 - s[:, 1]) / PX).astype(int), s[:, 2] - floor
        L = np.full((h, w), -9.0)
        np.maximum.at(L, (y.clip(0, h - 1), x.clip(0, w - 1)), z)
        G = np.max([heights(Path(pack) / "objects" / f"{q}.obj", e, n, e0, n1, w, h) for q in names], axis=0)
        roof = cv2.erode((G > 2.2).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        ok = roof & (L > 1.5)
        d = (G - L)[ok]
        near = d[np.abs(d) < 1.0]                       # leaves out trees above and wires, reported as their share
        off, spread = float(np.median(near)), float(np.percentile(np.abs(near - np.median(near)), 68))
        # outline: shift that fits the lidar best, and mean distance between the two edges
        A, B = (G > 2.2).astype(np.float32), ((L > 2.0) & (np.abs(L - cv2.dilate(G, np.ones((7, 7)))) < 1.2)).astype(np.uint8)
        B = cv2.morphologyEx(B, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)).astype(np.float32)
        best = max(((A * np.roll(np.roll(B, i, 0), j, 1)).sum() - (A * (1 - np.roll(np.roll(B, i, 0), j, 1))).sum() * .5 - ((1 - A) * np.roll(np.roll(B, i, 0), j, 1)).sum() * .5, -abs(i) - abs(j), i, j)
                   for i in range(-4, 5) for j in range(-4, 5))
        shift = np.hypot(best[2], best[3]) * PX
        wide = float((A.sum() - B.sum()) * PX * PX / (cv2.morphologyEx(A, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).sum() * PX / 2))
        name = "+".join(names)
        print(f"{name:15} roof height {off:+.2f} m (two thirds within {spread:.2f} m), {np.mean(np.abs(d) < 1):.0%} of cells comparable; outline shifted {shift:.2f} m, edge {wide:+.2f} m")
        if abs(off) > .25 or shift > .25 or abs(wide) > .25:
            bad.append(name)
    print("FAIL: " + ", ".join(bad) if bad else "PASS: roofs and outlines within 0.25 m of the lidar")
    return not bad


if __name__ == "__main__":
    sys.exit(0 if main(*sys.argv[1:3]) else 1)

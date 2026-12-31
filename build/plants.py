"""Find every shrub and tree around the airport in the lidar and save its position and height.

    python build/plants.py LIDAR.npy PACKDIR

Writes data/plants.json. Pavement and the footprints of the finished models are left out, so parked
aircraft, cars and roofs do not turn into bushes.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import box
from shapely.ops import unary_union

import site_plan as site
from geo import to_rwy
from layout import BUILDINGS

ROOT = Path(__file__).parents[1]
PX = .5
E0, N1, W, H = -500, 420, 2180, 1760                    # grid origin (north-west corner) and size


def footprint(path, e, n):
    """Outline mask of a finished model, straight down."""
    v, k = [], []
    for ln in open(path, encoding="utf8"):
        p = ln.split()
        if p and p[0] == "VT":
            v.append((float(p[1]), float(p[3])))
        elif p and p[0] in ("IDX", "IDX10"):
            k += map(int, p[1:])
        elif p and p[0] == "ATTR_LOD" and float(p[1]) > 0:
            break
    m = np.zeros((H, W), np.uint8)
    q = (np.array(v) + (e, -n) - (E0, -N1)) / PX        # x is east, z is south
    for t in np.array(k[:len(k) // 3 * 3]).reshape(-1, 3):
        cv2.fillConvexPoly(m, np.round(q[t] * 16).astype(np.int32), 1, shift=4)
    return m


def main(lidar, pack):
    a = np.load(lidar)
    e, n, z, c = a[:, 0], a[:, 1], a[:, 2], a[:, 3].astype(int)
    x, y = ((e - E0) / PX).astype(int), ((N1 - n) / PX).astype(int)
    ok = (x >= 0) & (x < W) & (y >= 0) & (y < H) & (c != 7) & (c != 18)
    x, y, z, c = x[ok], y[ok], z[ok], c[ok]
    g = c == 2
    s, k = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)
    np.add.at(s, (y[g], x[g]), z[g])
    np.add.at(k, (y[g], x[g]), 1)
    f = lambda sig: cv2.GaussianBlur(s, (0, 0), sig) / np.maximum(cv2.GaussianBlur(k, (0, 0), sig), 1e-6)
    ground = np.where(k > 0, s / np.maximum(k, 1), np.where(cv2.GaussianBlur(k, (0, 0), 2) > 1e-3, f(2), f(12)))
    top = np.full((H, W), -1e9, np.float32)
    np.maximum.at(top, (y[~g], x[~g]), z[~g])
    h = np.where(top > 0, top - ground, 0).astype(np.float32)

    keep = np.zeros((H, W), np.uint8)
    paint = lambda m, g, v: [cv2.fillPoly(m, [np.round((np.array([site.en(*p) for p in q.exterior.coords]) * (1, -1) - (E0, -N1)) / PX).astype(np.int32)], v)
                             for q in getattr(g, "geoms", [g])]
    paint(keep, site.PLATEAU.buffer(22), 1)
    paint(keep, unary_union([site.APRON.buffer(1.5), site.LOT.buffer(-1), site.ROAD.buffer(1), site.DRIVE.buffer(.5), *site.CONNECT, box(-42, -18, 958, 18)]), 0)
    # the infield hole of the apron is grass again; nothing tall grows there
    for name, pe, pn in BUILDINGS:
        keep[cv2.dilate(footprint(Path(pack) / "objects" / f"{name}.obj", pe, pn), np.ones((5, 5), np.uint8)) > 0] = 0
    h = np.where(keep > 0, h, 0)
    iy, ix = np.where((h >= .9) & (h < 30))
    o = np.argsort(-h[iy, ix])
    iy, ix = iy[o], ix[o]
    taken, out = np.zeros((H, W), bool), []
    yy, xx = np.mgrid[-14:15, -14:15]
    for j, i in zip(iy, ix):
        if taken[j, i]:
            continue
        v = float(h[j, i])
        r = min(max(1.1, .42 * v), 5) / PX
        d = (yy ** 2 + xx ** 2) <= r * r
        a0, a1, b0, b1 = max(j - 14, 0), min(j + 15, H), max(i - 14, 0), min(i + 15, W)
        near = d[a0 - j + 14:a1 - j + 14, b0 - i + 14:b1 - i + 14]
        # a lone return is a wire, a bird or a post; a plant fills its surroundings
        if ((h[a0:a1, b0:b1] > .35 * v) & near).sum() >= max(3, .3 * near.sum()):
            out.append((round(E0 + (i + .5) * PX, 1), round(N1 - (j + .5) * PX, 1), round(v, 1)))
        taken[a0:a1, b0:b1] |= near
    (ROOT / "data" / "plants.json").write_text(json.dumps({
        "_note": "Shrubs and trees measured from public-domain USGS 2023 lidar: E, N, height in metres (see build/geo.py)",
        "plants": out}, separators=(",", ":")).replace("],[", "],\n[") + "\n", newline="\n")
    v = np.array(out)
    print(len(out), "plants;", {f"{a}-{b} m": int(((v[:, 2] >= a) & (v[:, 2] < b)).sum()) for a, b in ((.9, 1.5), (1.5, 3), (3, 6), (6, 10), (10, 14), (14, 30))})
    print("over 9 m:", [tuple(p) for p in out if p[2] > 9][:24])


if __name__ == "__main__":
    main(*sys.argv[1:3])

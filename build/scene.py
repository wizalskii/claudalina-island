"""Turn the finished pack into a scene for preview.py: everything is read back from the scenery file and draped on a terrain mesh.

    python build/scene.py PACKDIR DSFTOOL.exe WORKDIR xpme|stock

Writes WORKDIR/scene/<mesh>.json. Plants are drawn as plain green shapes, because the library trees cannot be opened here.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import cv2
import mapbox_earcut as earcut
import numpy as np
from shapely.geometry import Polygon
from shapely.strtree import STRtree

import geo

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_dsf import parse  # noqa: E402

LIFT = {"ground": .02, "twy": .03, "west": .04, "east": .045, "hangar": .05, "apron": .055, "patio": .06, "floor": .06, "rwy": .07}


def flat(p):
    """Triangles of a polygon without holes smaller than a hand."""
    r = [np.array(p.exterior.coords)[:-1, :2]] + [np.array(h.coords)[:-1, :2] for h in p.interiors]
    v = np.vstack(r)
    return v, earcut.triangulate_float64(v, np.cumsum([len(a) for a in r]).astype(np.uint32)).reshape(-1, 3)


class Terrain:
    def __init__(self, tin):
        self.t = tin
        self.p = [Polygon(a[:, :2]) for a in tin]
        self.tree = STRtree(self.p)
        self.k = [np.linalg.lstsq(np.c_[a[:, :2], np.ones(3)], a[:, 2], rcond=None)[0] for a in tin]

    def z(self, e, n):
        from shapely.geometry import Point
        i = self.tree.nearest(Point(e, n))
        return float(self.k[i] @ (e, n, 1))

    def drape(self, poly, uv, lift):
        """Cut a polygon along the terrain triangles, as the simulator does."""
        P, T, U, n = [], [], [], 0
        for i in self.tree.query(poly):
            q = poly.intersection(self.p[i])
            for g in getattr(q, "geoms", [q]):
                if g.geom_type != "Polygon" or g.area < 1e-3:
                    continue
                v, t = flat(g)
                P.append(np.c_[v, np.c_[v, np.ones(len(v))] @ self.k[i] + lift])
                U.append(uv(v))
                T.append(t.astype(np.int64) + n)
                n += len(v)
        return np.vstack(P), np.vstack(T), np.vstack(U)


def blob(e, n, z, h, r):
    """Rough bush: a squashed eight-sided ball."""
    a = np.linspace(0, 2 * np.pi, 9)[:-1]
    v = [(e, n, z)] + [(e + r * f * np.cos(t), n + r * f * np.sin(t), z + h * k) for f, k in ((.8, .18), (1, .5), (.7, .85)) for t in a] + [(e, n, z + h)]
    t = [(0, 1 + (i + 1) % 8, 1 + i) for i in range(8)] + [(25, 17 + i, 17 + (i + 1) % 8) for i in range(8)]
    for b in (1, 9):
        for i in range(8):
            j = (i + 1) % 8
            t += [(b + i, b + j, b + 8 + j), (b + i, b + 8 + j, b + 8 + i)]
    return v, t


def main(pack, tool, work, mesh):
    pack, out = Path(pack).resolve(), Path(work).resolve() / "scene"
    out.mkdir(parents=True, exist_ok=True)
    txt = out / f"{mesh}_decoded.txt"
    subprocess.run([str(Path(tool).resolve()), "--dsf2text", str(pack / "Earth nav data/+30-120/+33-119.dsf"), str(txt)], check=True, capture_output=True)
    obj, pol = parse(txt.read_text())
    ter = Terrain(np.load(Path(work) / f"tin_{mesh}.npy"))
    en = lambda a: np.array([geo.ll2en(y, x) for x, y in np.asarray(a)[:, :2]])
    ground = []

    def add(name, pos, tri, uv, **k):
        f = out / f"{mesh}_{name}.npz"
        np.savez(f, pos=pos, tri=tri, uv=uv)
        ground.append({"npz": str(f).replace("\\", "/"), **k})
    # the terrain itself, with the public-domain aerial photo, much like satellite scenery shows it
    keep = [a for a in ter.t if np.hypot(*(a[:, :2].mean(0))) < 900]
    p = np.vstack(keep)
    x, y = geo.en2utm(p[:, 0], p[:, 1])
    add("terrain", p, np.arange(len(p)).reshape(-1, 3), np.c_[(np.array(x) - 367700) / 1200, (np.array(y) - 3696500) / 900], texture=str(Path(work).resolve() / "ref" / "naip_utm.png").replace("\\", "/"))
    for i, (f, prm, ws) in enumerate(pol):
        if f.endswith(".for"):
            continue
        name = Path(f).stem
        q = Polygon(en(ws[0]), [en(w) for w in ws[1:]]).buffer(0)
        if prm == 65535:
            a = np.vstack([np.array(w) for w in ws])
            e = np.vstack([en(w) for w in ws])
            K = np.linalg.lstsq(np.c_[e, np.ones(len(e))], a[:, 2:], rcond=None)[0]
            uv = lambda v, K=K: np.c_[v, np.ones(len(v))] @ K
        else:
            h = np.radians(prm)
            size = float(re.search(r"^SCALE\s+(\S+)", (pack / f).read_text(), re.M)[1])
            uv = lambda v, h=h, size=size: np.c_[v[:, 0] * np.cos(h) - v[:, 1] * np.sin(h), v[:, 0] * np.sin(h) + v[:, 1] * np.cos(h)] / size
        add(f"{i:02d}_{name}", *ter.drape(q, uv, LIFT[name.split("_")[0]]), texture=str(pack / f).replace("\\", "/").replace(".pol", ".dds"),
            normal=str(pack / f).replace("\\", "/").replace(".pol", "_NML.png"), alpha=prm == 65535, clip=prm == 65535)
    V, T, n, count = [], [], 0, 0
    H = {"pine_big": (15, 3.6), "pine_medium": (10.5, 2.8), "brazil_nut_medium": (9, 3.2), "shrubs_pines": (2.8, 1.3), "mexican_palm_big": (14, 1.6)}
    for f, prm, ws in pol:
        if f.endswith(".for"):
            h, r = H.get(Path(f).stem, (1.0, .6))
            for e, no in en(ws[0]):
                v, t = blob(e, no, ter.z(e, no) + (h - 2.4 if "palm" in f else 0), 2.4 if "palm" in f else h, r)
                V += v
                T += [(a + n, b + n, c + n) for a, b, c in t]
                n, count = n + len(v), count + 1
    g = out / "green.png"
    cv2.imwrite(str(g), np.full((8, 8, 3), (38, 62, 58), np.uint8))
    add("plants", np.array(V), np.array(T), np.zeros((len(V), 2)), texture=str(g).replace("\\", "/"))
    objects = []
    for k, f, lon, lat, hdg, z in obj:
        if f.startswith("lib/"):
            continue
        e, no = geo.ll2en(lat, lon)
        objects.append({"file": str(pack / f).replace("\\", "/"), "e": e, "n": no, "z": ter.z(e, no) + z, "hdg": hdg})
    for tag, extra in (("day", {"sun": [48, 215]}), ("late", {"sun": [16, 285]}), ("night", {"night": True})):
        (out / f"{mesh}_{tag}.json").write_text(json.dumps({"objects": objects, "ground": ground, "size": [1500, 844], "xplane": tag != "night", **extra}))
    z = lambda e, no: ter.z(e, no)
    print(len(objects), "objects,", len(ground), "ground pieces,", count, "plants; terrain height at terminal %.1f, RWY 04 %.1f, RWY 22 %.1f" % (z(77, -203), z(*geo.R04), z(*geo.R22)))


if __name__ == "__main__":
    main(*sys.argv[1:5])

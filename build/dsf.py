"""Write the overlay scenery file: ground textures, objects, plants and exclusion zones.

    python build/dsf.py PACKDIR DSFTOOL.exe WORKDIR

Writes PACKDIR/Earth nav data/+30-120/+33-119.dsf (and its text form in WORKDIR).
"""
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from shapely.geometry import Point, Polygon, box
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

import geo
import layout
import pavement as pv
import site_plan as site

ROOT = Path(__file__).parents[1]
LIB = "lib/vegetation/trees/"
# by measured height: library forest, lowest, highest
# the island's shrubs are evergreen; the library's leafy shrubs turn orange in autumn and bare in winter, so these are the ones that never change
SHRUB = "coniferous/shrubs_pines.for"
SPECIES = [("coniferous/pine_big.for", 12, 40), ("coniferous/pine_medium.for", 9.5, 12), ("evergreen/brazil_nut_medium.for", 7, 9.5), (SHRUB, 1.5, 7)]
CACTI = ["agave/agave_1_big.for", "agave/agave_2.for", "agave/yucca_1.for", "agave/agave_1_small.for"]
PALM, PALMS = "palm/mexican_palm_big.for", [(97, -151), (100, -162), (102, -165), (102, -170), (63, -184), (47.5, -196), (112.5, -335.5)]
SINGLE = 2 * 256 + 255                                  # forest parameter: one plant at every point


def ll(s, t):
    lat, lon = geo.en2ll(*site.en(s, t))
    return lon, lat


def sheets():
    """(pol file, parameter, [windings of (lon, lat, u, v) or (lon, lat)]) for every ground texture."""
    out = []
    for name in pv.SHEETS:
        s0, t0, s1, t1 = pv.bounds(name)
        r = box(s0, t0, s1, t1)
        if name in pv.CORE:
            r = pv.FINE.intersection(pv.inner(name)).simplify(.25)
        elif name == "ground":
            r = site.PLATEAU.buffer(12).simplify(1).intersection(r.buffer(-1))
        lap = .03 if name[:4] in ("rwy_", "twy_") else 0     # neighbours overlap, so that rounding never leaves a hairline gap
        for q in getattr(r, "geoms", [r]):
            if q.area < 1:
                continue
            w = []
            for ring, sign in [(q.exterior, 1), *((h, -1) for h in q.interiors)]:
                p = [(*ll(s - lap * (s < s0 + 1e-6), t - lap * (t < t0 + 1e-6)), (s - s0) / (s1 - s0), 1 - (t - t0) / (t1 - t0)) for s, t in ring.coords[:-1]]
                ccw = Polygon([a[:2] for a in p]).exterior.is_ccw
                w.append(p if ccw == (sign > 0) else p[::-1])          # outline anticlockwise, holes clockwise
            out.append((f"ground/{name}.pol", 65535, w))
    # tiles in the patio and under the terminal's roofs, concrete in the hangar: where the terrain rises above a floor, no soil shows
    tiles = unary_union([Polygon([site.en(*c) for c in site.PATIO.exterior.coords]), *site.FLOORS["terminal"]]).simplify(.05)
    for name, area, turn in (("patio", tiles, geo.RWY_HDG), ("floor", unary_union(site.FLOORS["hangar"]), 356)):
        for q in getattr(area, "geoms", [area]):
            p = orient(Polygon([geo.en2ll(*c)[::-1] for c in q.exterior.coords]))
            out.append((f"ground/{name}.pol", round(turn), [list(p.exterior.coords)[:-1]]))
    return out


def plants():
    """(library forest, [(E, N), …]) groups; three plants or more in each."""
    beds = unary_union([site.BED_NW, site.BED_NE])
    cactus = unary_union([site.OVAL, site.BED_S])
    path = Polygon([site.en(*p) for p in ((391.4, 178), (398, 178), (398, 199.5), (391.4, 199.5))])      # through the gateway
    g = defaultdict(list)
    for e, n, h in json.loads((ROOT / "data" / "plants.json").read_text())["plants"]:
        q = Point(geo.to_rwy(e, n))
        if path.contains(Point(e, n)) or np.hypot(e - 92.2, n + 311.4) < 7:                                # way in; utility pole and its wires
            continue
        if (-45 < q.x < 962 and -48 < q.y < 30) or np.hypot(e - layout.CIRCLE[0], n - layout.CIRCLE[1]) < 26:      # mown strip, windsock circle: equipment
            continue
        if h > 5 and min(np.hypot(e - a, n - b) for a, b in PALMS) < 5:
            continue
        if cactus.contains(q) and h < 2.5:
            g[CACTI[int(e * 7 + n * 3) % 4]].append((e, n))
        elif h < 1.5 and beds.contains(q):
            g[CACTI[1 + int(e * 7 + n * 3) % 3]].append((e, n))
        for f, a, b in SPECIES:
            if a <= h < b and not (cactus.contains(q) and h < 2.5):
                g[f].append((e, n))
                if f == SHRUB and h > 4.4:               # the library's shrubs end at 4.4 m: two of them fill the place of a bigger one
                    a = e * 7 + n * 3
                    g[f].append((e + 1.3 * np.cos(a), n + 1.3 * np.sin(a)))
    r = np.random.default_rng(5)
    for area in (site.OVAL, site.BED_S):                 # low cacti the lidar cannot tell from the ground
        x0, y0, x1, y1 = area.buffer(-1).bounds
        put = []
        for _ in range(400):
            p = (r.uniform(x0, x1), r.uniform(y0, y1))
            if area.buffer(-1).contains(Point(p)) and all(np.hypot(p[0] - a, p[1] - b) > 1.9 for a, b in put):
                put.append(p)
                g[CACTI[r.integers(4)]].append(site.en(*p))
    g[PALM] = PALMS
    out = []
    for f, pts in g.items():
        cell = defaultdict(list)
        for e, n in sorted(pts):
            cell[(int(e // 160), int(n // 160)) if len(pts) > 60 else 0].append((e, n))
        rest = []
        for c in cell.values():
            for i in range(0, len(c), 200):
                part = c[i:i + 200]
                (out.append((LIB + f, part)) if len(part) >= 3 else rest.extend(part))
        if rest:
            out.append((LIB + f, rest if len(rest) >= 3 else (rest + pts[:3])[:max(3, len(rest))]))
    return out


def exclusions():
    """Boxes (west, south, east, north) that clear what other sceneries put on the airport."""
    area = site.PLATEAU.buffer(18)

    def cover(step):
        s0, t0, s1, t1 = area.bounds
        o = []
        for s in np.arange(s0, s1, step):
            for t in np.arange(t0, t1, step):
                q = box(s, t, s + step, t + step).intersection(area)
                if q.area > .02 * step * step:
                    c = [ll(*p) for r in getattr(q, "geoms", [q]) for p in r.exterior.coords]
                    x, y = zip(*c)
                    o.append((min(x), min(y), max(x), max(y)))
        return o
    fine, coarse = cover(60), cover(260)
    return [("for", b) for b in fine] + [(k, b) for k in ("obj", "fac", "bch", "net", "lin", "pol", "str") for b in coarse]


def text():
    t = ["I", "800", "DSF2TEXT", "", "DIVISIONS 256", "PROPERTY sim/planet earth", "PROPERTY sim/overlay 1", "PROPERTY sim/creation_agent claudalina-island",
         "PROPERTY sim/require_object 1/0", "PROPERTY sim/require_agpoint 1/0", "PROPERTY sim/require_facade 1/0"]
    t += [f"PROPERTY sim/exclude_{k} {b[0]:.6f}/{b[1]:.6f}/{b[2]:.6f}/{b[3]:.6f}" for k, b in exclusions()]
    t += ["PROPERTY sim/west -119", "PROPERTY sim/east -118", "PROPERTY sim/north 34", "PROPERTY sim/south 33", ""]
    obj, sh, pl = layout.objects(), sheets(), plants()
    od, pd = list(dict.fromkeys(o[0] for o in obj)), list(dict.fromkeys([a[0] for a in sh] + [a[0] for a in pl]))
    t += [f"OBJECT_DEF {n if n.startswith('lib/') else f'objects/{n}.obj'}" for n in od] + [f"POLYGON_DEF {n}" for n in pd] + [""]
    for name, prm, ws in sh:
        t.append(f"BEGIN_POLYGON {pd.index(name)} {prm} {len(ws[0][0])}")
        for w in ws:
            t += ["BEGIN_WINDING", *("POLYGON_POINT " + " ".join(f"{v:.9f}" for v in p) for p in w), "END_WINDING"]
        t.append("END_POLYGON")
    for name, pts in pl:
        t += [f"BEGIN_POLYGON {pd.index(name)} {SINGLE} 2", "BEGIN_WINDING"]
        t += ["POLYGON_POINT {1:.9f} {0:.9f}".format(*geo.en2ll(e, n)) for e, n in pts]
        t += ["END_WINDING", "END_POLYGON"]
    for n, e, no, h, z in obj:
        lat, lon = geo.en2ll(e, no)
        t.append(f"OBJECT_AGL {od.index(n)} {lon:.9f} {lat:.9f} {h:.3f} {z:.3f}" if z else f"OBJECT {od.index(n)} {lon:.9f} {lat:.9f} {h:.3f}")
    return "\n".join(t) + "\n"


def main(pack, tool, work):
    out = Path(pack) / "Earth nav data" / "+30-120" / "+33-119.dsf"
    out.parent.mkdir(parents=True, exist_ok=True)
    src = Path(work) / "+33-119.txt"
    src.write_text(text(), newline="\n")
    r = subprocess.run([str(Path(tool).resolve()), "--text2dsf", str(src), str(out)], capture_output=True, text=True)
    print((r.stdout + r.stderr).strip()[-400:])
    if r.returncode or not out.exists():
        sys.exit("DSFTool failed")
    n = src.read_text()
    print(out.stat().st_size, "bytes;", n.count("BEGIN_POLYGON"), "polygons,", n.count("\nOBJECT ") + n.count("\nOBJECT_AGL "), "objects,", n.count("sim/exclude_"), "exclusion boxes")


if __name__ == "__main__":
    main(*sys.argv[1:4])

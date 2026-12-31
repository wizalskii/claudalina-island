"""Building parts shared by the terminal, hangar and outbuildings."""
import math

import numpy as np
from shapely.geometry import Point, Polygon

from kit import ALL, FAR, MID, NEAR, Z, Frame, roof_facets, unit


def setup(k):
    """Trim strips and the roof-tile sheet every Spanish-style building uses."""
    k.make_trim("wood", "wood", 4.0, .5, 1.3)
    k.make_trim("tile_end", "tile_end", .6, .25, 1.2)
    k.make_trim("tile_pan", "tile_pan", 1.6, .4, 1.4)
    k.make_trim("metal", "metal", 2.0, .3, .8)
    k.make_trim("white", "white_paint", 2.0, .4, .8)
    k.trims["white_paint"] = k.trims["white"]
    k.make_trim("dark", "dark", .6, .3, .5)
    k.tile_sheet()


# ---- openings
def window(cols=2, rows=1, glass="glass_dark", frame="wood", fw=.06, mw=.035, transom=None, dens=1.1):
    def fill(k, f, s0, s1, a, b, d):
        g = d + .015
        w, h = s1 - s0, b - a
        k.face([f.at(s0, a, g), f.at(s1, a, g), f.at(s1, b, g), f.at(s0, b, g)], glass, uv=[(0, 0), (w, 0), (w, h), (0, h)],
               lod=NEAR | MID, dens=dens)
        k.face([f.at(s0, a, .02), f.at(s1, a, .02), f.at(s1, b, .02), f.at(s0, b, .02)], glass, uv=[(0, 0), (w, 0), (w, h), (0, h)],
               lod=FAR, dens=dens * .3)
        R, c = f.rot(), g + .025
        t = "wood" if frame == "wood" else frame
        for s in (s0 + fw / 2, s1 - fw / 2):
            k.box(f.at(s, (a + b) / 2, c), (fw, .06, h), R, frame, trim=t, lod=NEAR | MID, skip="YzZ")
        for z in (a + fw / 2, b - fw / 2):
            k.box(f.at((s0 + s1) / 2, z, c), (w - 2 * fw, .06, fw), R, frame, trim=t, lod=NEAR | MID, skip="YxX")
        for i in range(1, cols):
            k.box(f.at(s0 + w * i / cols, (a + b) / 2, c - .006), (mw, .045, h - 2 * fw), R, frame, trim=t, lod=NEAR | MID, skip="YzZ")
        zs = [a + h * i / rows for i in range(1, rows)] + ([a + transom] if transom else [])
        for z in zs:
            k.box(f.at((s0 + s1) / 2, z, c - .008), (w - 2 * fw, .04, mw), R, frame, trim=t, lod=NEAR | MID, skip="YxX")
    return fill


def door(mat="door", frame="wood", dens=1.1, handle=True):
    def fill(k, f, s0, s1, a, b, d):
        w, h = s1 - s0, b - a
        for lod, g, q in ((NEAR | MID, d + .02, dens), (FAR, .02, dens * .3)):
            k.face([f.at(s0, a, g), f.at(s1, a, g), f.at(s1, b, g), f.at(s0, b, g)], mat, uv=[(0, 0), (w, 0), (w, h), (0, h)], lod=lod, dens=q)
        if handle:
            p = f.at(s1 - .09, a + 1.0, d + .06)
            k.tube([p, p + f.u * -.1], .012, "metal", 6, NEAR, trim="metal")
        for s in (s0 + .03, s1 - .03):
            k.box(f.at(s, (a + b) / 2, d + .04), (.06, .07, h), f.rot(), frame, trim=frame if frame in k.trims else "wood", lod=NEAR, skip="YzZ")
    return fill


def niche(depth=.35):
    def fill(k, f, s0, s1, a, b, d):
        k.face([f.at(s0, a, d), f.at(s1, a, d), f.at(s1, b, d), f.at(s0, b, d)], "stucco", lod=NEAR | MID)
    return fill


def O(s0, s1, z0, z1, fill, **k):
    return dict(s0=s0, s1=s1, z0=z0, z1=z1, fill=fill, **k)


# ---- roofs and walls
def zmin(planes, e, n):
    return min(a * e + b * n + c for a, b, c in planes)


def edge_profile(poly, planes, i):
    """Roof height along edge i of the eaves polygon, including the ridge crossing."""
    p, q = np.array(poly[i], float), np.array(poly[(i + 1) % len(poly)], float)
    L = np.linalg.norm(q - p)
    s = np.unique(np.r_[0, 1, [t for x in range(len(planes)) for y in range(x) for t in [_cross(planes[x], planes[y], p, q)] if t is not None]])
    return [(t * L, zmin(planes, *(p + (q - p) * t))) for t in s]


def _cross(A, B, p, q):
    f = lambda m: (A[0] - B[0]) * m[0] + (A[1] - B[1]) * m[1] + A[2] - B[2]
    u, v = f(p), f(q)
    if u * v < 0:
        return u / (u - v)
    return None


def tile_roof(k, poly, planes, lift=.06, thick=.09, bake=False, seg=4, rafters=.5, under="wood_under", ridges=True, skip_fascia=()):
    """Clay tile roof over an eaves polygon; planes are the tile tops measured by lidar."""
    pl = [(a, b, c - lift) for a, b, c in planes]
    fac = roof_facets(poly, pl)
    for i, p in fac:
        n = unit([-pl[i][0], -pl[i][1], 1])
        k.face(p, "tile_pan", lod=NEAR, dens=.28)
        k.tiles(p, bake=bake, seg=seg)
        k.face(p + [0, 0, .075], "tile_far", lod=MID | FAR, dens=.42)
        k.face((p - [0, 0, thick])[::-1], under, lod=NEAR | MID, dens=.3)
    P = Polygon(poly)
    for i in range(len(poly)):
        if i in skip_fascia:
            continue
        a, b = np.array(poly[i], float), np.array(poly[(i + 1) % len(poly)], float)
        L = np.linalg.norm(b - a)
        pr = edge_profile(poly, pl, i)
        f = Frame(a, b)
        for (s0, z0), (s1, z1) in zip(pr[:-1], pr[1:]):
            k.face([f.at(s0, z0 - thick), f.at(s1, z1 - thick), f.at(s1, z1 + .01), f.at(s0, z0 + .01)], "wood", dens=.6, grain=f.u, jitter=True)
        # rafter tails only below the low edges
        mid = (a + b) / 2
        g = min(pl, key=lambda q: q[0] * mid[0] + q[1] * mid[1] + q[2])
        if rafters and (-g[0] * f.n[0] - g[1] * f.n[1]) > .5 * math.hypot(g[0], g[1]):
            m = max(2, int(L / rafters))
            for j in range(m):
                s = L * (j + .5) / m
                e = f.at(s, 0)
                z = zmin(pl, e[0], e[1]) - thick - .07
                inn = f.at(s, 0, -.62)
                z2 = zmin(pl, inn[0], inn[1]) - thick - .07
                k.beam([inn[0], inn[1], z2], [e[0] - f.n[0] * .04, e[1] - f.n[1] * .04, z], .085, .14, trim="wood", lod=NEAR)
    if ridges:
        done = []
        for i, p in fac:
            for j in range(len(p)):
                a, b = p[j], p[(j + 1) % len(p)]
                m = (a[:2] + b[:2]) / 2
                if P.exterior.distance(Point(m)) < .08 or np.linalg.norm(b - a) < .4:
                    continue
                if any(np.linalg.norm((a + b) / 2 - q) < .05 for q in done):
                    continue
                done.append((a + b) / 2)
                lo, hi = (a, b) if a[2] <= b[2] else (b, a)
                k.ridge(lo, hi)
    return fac


def block_walls(k, poly, planes, over=.5, z0=-2.5, openings=None, mat="stucco", drop=.15, skip=(), found=True, dens=1.0, tint=(1, 1, 1)):
    """Walls below a roof block, inset by the overhang. openings: {compass direction: [...]}."""
    P = Polygon(poly).buffer(-over, join_style=2) if over else Polygon(poly)
    r = np.array(P.exterior.coords[:-1])
    if not P.exterior.is_ccw:
        r = r[::-1]
    pl = [(a, b, c - drop) for a, b, c in planes]
    frames = {}
    for i in range(len(r)):
        a, b = r[i], r[(i + 1) % len(r)]
        if np.linalg.norm(b - a) < .15:
            continue
        az = math.degrees(math.atan2(b[1] - a[1], -(b[0] - a[0]))) % 360
        if any(abs((az - s + 180) % 360 - 180) < 22 for s in skip):
            continue
        op = next((v for q, v in (openings or {}).items() if abs((az - q + 180) % 360 - 180) < 22), [])
        f = k.wall(a, b, 0.0, edge_profile(r, pl, i), mat, op, dens=dens, tint=tint)
        frames[round(az)] = f
        if found:
            k.face([f.at(0, z0, .02), f.at(f.len, z0, .02), f.at(f.len, .06, .02), f.at(0, .06, .02)], "foundation", dens=.3)
    return frames


# ---- timber work
def post(k, x, y, z0, z1, w=.2, mat="wood", rot=0.0, lod=ALL, foot=True):
    c, s = math.cos(rot), math.sin(rot)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    k.box((x, y, (z0 + z1) / 2), (w, w, z1 - z0), R, mat, skip="zZ", lod=lod, dens=.8)
    if foot:
        k.box((x, y, z0 + .02), (w + .04, w + .04, .12), R, "wood", skip="z", lod=NEAR, trim="wood")


def balustrade(k, f, s0, s1, z, h=.95, out=0.0, pitch=.235):
    """Swiss-style board railing with a diamond cut between every pair of boards."""
    R = f.rot()
    L = s1 - s0
    m = max(2, int(round(L / pitch)))
    p = L / m
    g, dw, dh = .018, .052, .105                       # half gap, diamond half width and half height

    def board(kk, flip):
        w = p / 2
        zl = .30 if flip else .62
        zr = .62 if flip else .30
        ring = [(-w + g, 0), (w - g, 0), (w - g, zr - dh), (w - g - dw, zr), (w - g, zr + dh), (w - g, h - .06),
                (-w + g, h - .06), (-w + g, zl + dh), (-w + g + dw, zl), (-w + g, zl - dh)]
        F = [np.array([x, .016, y]) for x, y in ring]
        B = [np.array([x, -.016, y]) for x, y in ring]
        # local axes: x along, y inwards, z up
        kk.face([F[i] for i in range(len(F))][::-1], "board", lod=NEAR, dens=1.3, grain=(0, 0, 1))
        kk.face(B, "board", lod=NEAR, dens=.8, grain=(0, 0, 1))
        for i in range(len(F)):
            j = (i + 1) % len(F)
            kk.face([F[i], F[j], B[j], B[i]], "wood", lod=NEAR, trim="wood")

    for flip in (False, True):
        at = [(R, f.at(s0 + p * (j + .5), z, out)) for j in range(m) if (j % 2 == 1) == flip]
        k.instance(lambda q, fl=flip: board(q, fl), at, bake_at=len(at) // 2)
    mid = f.at((s0 + s1) / 2, 0, 0)
    q = [f.at(s0, z, out + .02), f.at(s1, z, out + .02), f.at(s1, z + h - .06, out + .02), f.at(s0, z + h - .06, out + .02)]
    k.face(q, "board_far", lod=MID | FAR, dens=.6, uv=[(0, 0), (L, 0), (L, h - .06), (0, h - .06)])
    q = [f.at(s1, z, out - .02), f.at(s0, z, out - .02), f.at(s0, z + h - .06, out - .02), f.at(s1, z + h - .06, out - .02)]
    k.face(q, "board_far", lod=MID | FAR, dens=.3, uv=[(0, 0), (L, 0), (L, h - .06), (0, h - .06)])
    k.box(f.at((s0 + s1) / 2, z + h - .03, out), (L + .06, .13, .065), R, "wood", lod=NEAR | MID, dens=.9)
    for zz in (.13, h - .17):
        k.box(f.at((s0 + s1) / 2, z + zz, out - .045), (L, .05, .08), R, "wood", lod=NEAR, trim="wood")


def deco(k, f, s, z, i, size=.15, out=.006, lod=NEAR | MID):
    """Painted ceramic tile set into the stucco; the same pattern shares one texture."""
    key = f"deco{i % 8}"
    h = size / 2
    p = [f.at(s - h, z - h, out), f.at(s + h, z - h, out), f.at(s + h, z + h, out), f.at(s - h, z + h, out)]
    if key not in k.trims:
        k.trims[key] = (k.face(p, f"img:{key}:{size}:{size}", uv=[(0, 0), (size, 0), (size, size), (0, size)], dens=3.2, lod=lod), size, size)
    else:
        t = np.array([[0, 1, 2], [0, 2, 3]])
        uv = np.array([(0, 0), (size, 0), (size, size), (0, size)], float)
        P = np.array(p)
        k.add(P[t], np.tile(f.n, (2, 3, 1)), uv[t], f"img:{key}:{size}:{size}", k.trims[key][0], lod, bake=False)


# ---- furniture
def bench(k, x, y, z, rot):
    c, s = math.cos(rot), math.sin(rot)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    T = lambda a, b, h: np.array([x, y, z]) + R @ np.array([a, b, h])
    for e in (-.82, .82):
        k.box(T(e, -.03, .21), (.07, .42, .42), R, "white_paint", trim="white", lod=NEAR)
        k.beam(T(e, .16, .40), T(e, .27, .86), .07, .09, "white_paint", trim="white", lod=NEAR)
        k.box(T(e, -.02, .60), (.07, .44, .05), R, "white_paint", trim="white", lod=NEAR)
    for b in (-.18, -.05, .08):
        k.box(T(0, b, .44), (1.95, .115, .035), R, "wood", trim="wood", lod=NEAR)
    for b, h in ((.20, .58), (.235, .72), (.265, .84)):
        k.box(T(0, b, h), (1.95, .035, .10), R, "wood", trim="wood", lod=NEAR)


def pot(k, x, y, z, mat="glaze_blue", h=.55, r=.22, plant=True):
    a = [(.0, .62), (.08, .72), (.35, .98), (.62, 1.0), (.86, .86), (.93, .95), (1.0, .97)]
    key = f"pot_{mat}"

    def one(q):
        q.tube([(0, 0, p * h) for p, _ in a], [w * r for _, w in a], mat, 14, NEAR | MID, dens=1.0)
        q.face([(math.cos(t) * r * .85, math.sin(t) * r * .85, h * .93) for t in np.linspace(0, 2 * math.pi, 13)[:-1]], "soil", lod=NEAR, dens=.6)
    pots = k.__dict__.setdefault("_pots", {})
    pots.setdefault(key, [one, []])[1].append((np.eye(3), np.array([x, y, z])))


def flush_pots(k):
    for one, at in k.__dict__.pop("_pots", {}).values():
        k.instance(one, at)


def wall_lamp(k, f, s, z, watts=25, out=.0):
    """Small shaded lantern; it also lights the night texture."""
    p = f.at(s, z, out)
    k.box(p + f.n * .05, (.10, .10, .10), f.rot(), "metal_dark", trim="dark", lod=NEAR)
    k.box(p + f.n * .15 - Z * .02, (.13, .13, .20), f.rot(), "lamp", lod=NEAR | MID, dens=.6)
    k.box(p + f.n * .15 + Z * .10, (.18, .18, .04), f.rot(), "metal_dark", trim="dark", lod=NEAR)
    k.lights.append((*(p + f.n * .32 - Z * .05), watts, (1.0, .74, .42), "lamp"))

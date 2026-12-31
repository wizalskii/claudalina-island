"""Terminal, control tower, Nature Center and patio of the Airport in the Sky.

Roof planes and outlines come from the 2023 USGS lidar (data/measurements.json);
windows, doors, balconies and colours follow photographs taken at the airport.
Heights are above the ground beside the terminal.
"""
import json
import math
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, Polygon

from kit import ALL, FAR, MID, NEAR, Z, Frame, Kit, plane_at, unit
from parts import *

M = json.loads((Path(__file__).parents[2] / "data" / "measurements.json").read_text())
_p = M["terminal_planes"]
PL = {k: (v["de"], v["dn"], v["z"] - v["de"] * v["e"] - v["dn"] * v["n"]) for k, v in _p.items()}
FLOOR = .12


def tilted(z, e, n, slope, az):
    return plane_at(z, e, n, slope, az)


# ---------------------------------------------------------------- main wing
def vents(k, f, s, z, n=8, pitch=.27):
    for i in range(n):
        p = f.at(s + (i - (n - 1) / 2) * pitch, z)
        k.tube([p - f.n * .03, p + f.n * .07], .065, "tile_end", 8, NEAR, trim="tile_end")
        k.face([p + f.n * .06 + f.u * math.cos(t) * .055 + Z * math.sin(t) * .055 for t in np.linspace(0, 2 * math.pi, 9)[:-1]],
               "dark", trim="dark", lod=NEAR | MID)


def main_wing(k):
    two = [PL["MW"], PL["ME"]]
    tile_roof(k, [(87.1, -222.0), (97.9, -222.0), (97.9, -206.2), (87.1, -206.2)], two, bake=True, rafters=.6)
    shop = lambda a, b, c=2: O(a, b, 1.0, 2.2, window(c, 1, "glass_shop"), sill="tile_floor")
    W = [shop(.7, 2.7), shop(3.5, 5.7, 3), O(6.6, 8.4, FLOOR, 2.25, window(2, 1, "glass_shop", fw=.09)), shop(9.2, 11.4, 3), shop(12.0, 14.2, 3)]
    E = [O(1.2, 3.4, 1.0, 2.2, window(3)), O(4.6, 6.4, FLOOR, 2.2, window(2, fw=.09)), O(7.6, 9.8, 1.0, 2.2, window(3)), O(11.2, 13.4, 1.0, 2.2, window(3))]
    F = block_walls(k, [(87.1, -222.0), (97.9, -222.0), (97.9, -206.2), (87.1, -206.2)], two, .55, openings={270: W, 90: E}, skip=(180,))
    f = F[270]
    for i, s in enumerate((3.1, 6.1, 8.8, 11.7)):
        for j, z in enumerate((.6, 1.05, 1.5, 1.95)):
            deco(k, f, s, z, i + j)
    # the gable steps back twice towards the stone chimney
    s1 = [(89.6, -224.2), (95.2, -224.2), (95.2, -221.9), (89.6, -221.9)]
    tile_roof(k, s1, two, rafters=0, skip_fascia=(2,), ridges=True)
    g = k.wall((87.65, -221.45), (97.35, -221.45), 0, [(0, 3.62), (4.75, 4.42), (9.7, 3.6)], "stucco")
    vents(k, g, 1.6, 3.12, 6)
    g = k.wall((90.0, -223.75), (94.8, -223.75), 2.6, [(0, 4.12), (2.4, 4.45), (4.8, 4.08)], "stucco")
    vents(k, g, 1.3, 3.95, 5)
    for a, b in (((90.0, -221.4), (90.0, -223.75)), ((94.8, -223.75), (94.8, -221.4))):
        k.wall(a, b, 2.6, 4.1, "stucco", dens=.6)
    chimney(k)


def chimney(k):
    """Big rubble-stone chimney with a flared ledge and a rough crown."""
    c = np.array([92.7, -222.75])
    levels = [(3.6, 2.15, 1.55), (5.7, 1.95, 1.4)]
    for (z0, w0, d0), (z1, w1, d1) in zip(levels[:-1], levels[1:]):
        a = [(-w0 / 2, -d0 / 2, z0), (w0 / 2, -d0 / 2, z0), (w0 / 2, d0 / 2, z0), (-w0 / 2, d0 / 2, z0)]
        b = [(-w1 / 2, -d1 / 2, z1), (w1 / 2, -d1 / 2, z1), (w1 / 2, d1 / 2, z1), (-w1 / 2, d1 / 2, z1)]
        for i in range(4):
            j = (i + 1) % 4
            k.face([(c[0] + x, c[1] + y, z) for x, y, z in (a[i], a[j], b[j], b[i])], "stone")
    k.box((*c, 5.77), (2.42, 1.86, .15), None, "stone", skip="")
    k.box((*c, 6.25), (1.85, 1.32, .82), None, "stone", skip="zZ")
    k.box((*c, 6.70), (2.0, 1.46, .13), None, "stone", skip="")
    r = k.rng
    for i in range(16):                                # loose stones along the crown
        t = i / 16 * 2 * math.pi
        x, y = np.clip(1.5 * math.cos(t), -.86, .86), np.clip(1.3 * math.sin(t), -.6, .6)
        k.box((c[0] + x, c[1] + y, 6.80), (r.uniform(.2, .34), r.uniform(.18, .28), r.uniform(.1, .2)),
              Frame((0, 0), (math.cos(r.uniform(-.4, .4)), math.sin(r.uniform(-.4, .4)))).rot(), "stone", skip="z", lod=NEAR, dens=.7)
    k.face([(c[0] - .6, c[1] - .35, 6.78), (c[0] + .6, c[1] - .35, 6.78), (c[0] + .6, c[1] + .35, 6.78), (c[0] - .6, c[1] + .35, 6.78)], "dark", trim="dark")


def cupola(k):
    c = np.array([90.7, -227.7])
    a = .16
    ax = np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
    sq = lambda h: [tuple(c + ax.T @ np.array(p)) for p in ((-h, -h), (h, -h), (h, h), (-h, h))]
    base = sq(.82)
    for i in range(4):
        f = k.wall(base[i], base[(i + 1) % 4], 2.8, 3.72, "stucco", dens=.9)
        vents(k, f, .82, 3.5, 4, .24)
        up = sq(.74)
        k.wall(up[i], up[(i + 1) % 4], 3.70, 4.06, "wood", dens=.9)
    e = sq(1.12)
    P = [plane_at(4.62, c[0], c[1], .42, 180 - math.degrees(a) + d) for d in (0, -90, 180, 90)]
    tile_roof(k, e, P, rafters=.45)


# ---------------------------------------------------------------- arcade and south wing
def arcade(k):
    ar = [(83.4, -209.6), (83.3, -222.05), (87.7, -222.05), (87.7, -206.3), (84.6, -207.2)]
    tile_roof(k, ar, [PL["AR"]], rafters=.55, skip_fascia=(1, 2, 3, 4), ridges=False, under="wood_under")
    for (x, y), (x2, y2) in zip([(83.8, -209.7), (83.75, -213.6), (83.75, -217.5), (83.72, -221.6), (82.85, -224.9), (81.95, -227.6), (81.25, -229.5)][:-1],
                                [(83.75, -213.6), (83.75, -217.5), (83.72, -221.6), (82.85, -224.9), (81.95, -227.6), (81.25, -229.5)]):
        post(k, x, y, -1.2, 2.16)
        k.beam((x, y, 2.24), (x2, y2, 2.24), .16, .24, "wood", lod=ALL, dens=.8)
        k.beam((x - .28, y, 2.17), (x + 3.7, y, 2.60), .10, .16, trim="wood", lod=NEAR)
        d = unit([x2 - x, y2 - y, 0])
        for sgn, q in ((1, (x, y)), (-1, (x2, y2))):   # knee braces
            k.beam((q[0] + d[0] * sgn * .07, q[1] + d[1] * sgn * .07, 1.72), (q[0] + d[0] * sgn * .52, q[1] + d[1] * sgn * .52, 2.14), .09, .10, trim="wood", lod=NEAR)
    post(k, 81.25, -229.5, -1.2, 2.16)
    fl = [(83.45, -207.9), (83.4, -222.0), (80.95, -229.85), (84.95, -231.1), (87.7, -222.0), (87.7, -206.6)]
    k.face([(x, y, FLOOR) for x, y in fl], "tile_floor", lod=NEAR | MID, dens=.8)
    for a, b in zip(fl[:3], fl[1:4]):
        f = Frame(a, b)
        k.face([f.at(0, -1.5), f.at(f.len, -1.5), f.at(f.len, FLOOR), f.at(0, FLOOR)], "foundation", lod=NEAR | MID, dens=.3)
    for y in (-211.4, -215.9, -219.3):
        bench(k, 86.95, y, FLOOR, math.pi / 2 * 3)
    for x, y, m in ((84.15, -210.6, "glaze_blue"), (84.1, -212.6, "glaze_blue"), (87.2, -213.2, "glaze_yellow"), (84.1, -216.6, "glaze_blue"),
                    (87.2, -217.4, "glaze_yellow"), (84.1, -218.6, "glaze_blue"), (83.4, -223.6, "glaze_blue")):
        pot(k, x, y, FLOOR, m)
    for x, y in ((84.2, -214.6), (84.15, -220.5)):
        k.box((x, y, FLOOR + .5), (.55, .55, 1.0), None, "bin", skip="z", lod=NEAR, dens=.6)
    sign = Frame((83.62, -213.0), (83.62, -214.6))
    k.box(sign.at(.8, 2.02, .0), (1.5, .04, .28), sign.rot(), "wood", trim="wood", lod=NEAR, skip="y")
    k.face([sign.at(.05, 1.88, .025), sign.at(1.55, 1.88, .025), sign.at(1.55, 2.16, .025), sign.at(.05, 2.16, .025)], "img:sign_bus:1.5:0.28",
           uv=[(0, 0), (1.5, 0), (1.5, .28), (0, .28)], lod=NEAR, dens=2.0)


def south_wing(k):
    two = [PL["SW_"], PL["SE_"]]
    roof = [(80.85, -229.9), (94.6, -234.35), (98.0, -222.0), (83.35, -222.0)]
    tile_roof(k, roof, two, rafters=.55, skip_fascia=(2,))
    ring = [(87.45, -221.6), (84.95, -230.68), (94.2, -233.68), (97.35, -222.2)]
    pl = [(a, b, c - .15) for a, b, c in two]
    win = lambda a, b, c=2: O(a, b, 1.0, 2.15, window(c), sill="tile_floor")
    ops = {0: [win(1.0, 2.6), O(3.6, 4.55, FLOOR, 2.15, door()), win(5.6, 7.6, 3)],
           1: [win(1.2, 2.8), O(3.7, 4.65, FLOOR, 2.1, door()), win(5.6, 7.4, 3)],
           2: [win(1.5, 3.3), win(5.2, 7.0), win(8.6, 10.4)]}
    for i in range(3):
        f = k.wall(ring[i], ring[i + 1], 0, edge_profile(ring, pl, i), "stucco", ops[i])
        k.face([f.at(0, -2.5, .02), f.at(f.len, -2.5, .02), f.at(f.len, .06, .02), f.at(0, .06, .02)], "foundation", dens=.3)
        if i == 1:
            vents(k, f, 5.2, 2.92, 8)
            g = f
        if i == 0:
            for j, s in enumerate((3.1, 5.1)):
                for m, z in enumerate((.6, 1.05, 1.5, 1.95)):
                    deco(k, f, s, z, j + m + 3)
    # battered white pier at the arcade's south end
    f = Frame(*[(83.75, -230.2), (84.95, -230.6)])
    a, b = f.at(0, 0, .45), f.at(f.len, 0, .45)
    t0, t1, u0, u1 = f.at(.15, 2.5, .05), f.at(f.len, 2.55, .05), f.at(.15, 2.5, -.4), f.at(f.len, 2.55, -.4)
    c, d = f.at(0, 0, -.45), f.at(f.len, 0, -.45)
    for q in ([a, b, t1, t0], [d, c, u0, u1], [c, a, t0, u0], [b, d, u1, t1]):
        k.face(q, "stucco")
    for q in ([a, b], [d, c], [c, a], [b, d]):
        k.face([q[0] - Z * 2, q[1] - Z * 2, q[1], q[0]], "foundation", dens=.3)
    # tiled awning on timber brackets
    w = [g.at(.35, 0, -.04)[:2], g.at(8.9, 0, -.04)[:2], g.at(8.9, 0, 1.22)[:2], g.at(.35, 0, 1.22)[:2]]
    tile_roof(k, [tuple(w[3]), tuple(w[2]), tuple(w[1]), tuple(w[0])], [PL["AWN"]], rafters=.5, skip_fascia=(2,), ridges=False)
    for s in (.6, 3.4, 6.2, 8.65):
        k.beam(g.at(s, 1.45, .05), g.at(s, 2.18, 1.0), .11, .13, "wood", trim="wood", lod=NEAR | MID)
        k.beam(g.at(s, 2.22, .0), g.at(s, 2.18, 1.15), .11, .13, "wood", trim="wood", lod=NEAR | MID)


def east_patio(k):
    """Slatted cover over the restaurant patio."""
    z = lambda e: 3.02 - .10 * (e - 99.8)
    for y in np.arange(-221.6, -206.8, .42):
        k.beam((97.5, y, z(97.5)), (101.6, y, z(101.6)), .06, .13, "wood", trim="wood", lod=NEAR | MID)
    for x in (98.3, 99.3, 100.3, 101.3):
        k.beam((x, -221.9, z(x) + .09), (x, -206.7, z(x) + .09), .05, .05, "wood", trim="wood", lod=NEAR)
    k.beam((101.2, -221.9, z(101.2) - .17), (101.2, -206.7, z(101.2) - .17), .14, .22, "wood", dens=.6)
    for y in (-221.6, -217.9, -214.2, -210.5, -207.0):
        post(k, 101.2, y, -2.5, z(101.2) - .27, .15)
    k.face([(97.3, -222, .06), (101.6, -222, .06), (101.6, -206.6, .06), (97.3, -206.6, .06)], "tile_floor", lod=NEAR | MID, dens=.45)
    for a, b in (((97.35, -222), (101.6, -222)), ((101.6, -222), (101.6, -206.6)), ((101.6, -206.6), (97.35, -206.6))):
        f = Frame(a, b)
        k.face([f.at(0, -2.5), f.at(f.len, -2.5), f.at(f.len, .06), f.at(0, .06)], "foundation", dens=.3, lod=NEAR | MID)
    for y in (-219.5, -215.2, -211.0):                # picnic tables
        k.box((99.8, y, .80), (.76, 1.8, .05), None, "wood", trim="wood", lod=NEAR)
        for dx in (-.68, .68):
            k.box((99.8 + dx, y, .50), (.26, 1.8, .05), None, "wood", trim="wood", lod=NEAR)
        for dy in (-.6, .6):
            for sg in (-1, 1):
                k.beam((99.8 + sg * .62, y + dy, .06), (99.8 - sg * .2, y + dy, .78), .05, .09, trim="wood", lod=NEAR)


# ---------------------------------------------------------------- north-east rooms
def north_rooms(k):
    win = lambda a, b, c=2: O(a, b, 1.0, 2.05, window(c), sill="stucco")
    n1 = [(83.2, -190.2), (92.9, -197.7), (96.0, -193.6), (86.3, -186.0)]
    tile_roof(k, n1, [PL["N1nw"], PL["N1ne"], PL["N1sw"], PL["Xe"]], seg=3, rafters=.6)
    block_walls(k, n1, [PL["N1nw"], PL["N1ne"], PL["N1sw"], PL["Xe"]], .45,
                openings={40: [win(1.4, 3.0), win(4.6, 6.2), win(8.2, 9.8)], 303: [win(1.4, 2.8)]})
    x = [(83.9, -195.6), (84.5, -197.5), (91.5, -199.5), (95.0, -195.3), (92.0, -191.5), (85.6, -191.5)]
    tile_roof(k, x, [PL["Xw"], PL["Xe"]], seg=3, rafters=0, ridges=True)
    block_walls(k, x, [PL["Xw"], PL["Xe"]], .4)
    n2 = [(86.6, -204.4), (87.6, -206.6), (98.0, -206.6), (100.5, -203.9), (100.1, -201.9), (94.3, -196.2), (90.0, -198.0)]
    pl = [PL["N2ne"], PL["N2sw"], PL["N2se"]]
    tile_roof(k, n2, pl, seg=3, rafters=.6)
    block_walls(k, n2, pl, .45, openings={45: [win(1.2, 2.8), win(4.2, 5.8)]})
    r = [(76.1, -198.3), (80.4, -202.0), (83.6, -197.6), (79.6, -194.0)]
    pr = [PL["Rnw"], PL["Rsw"], PL["Rne"]]
    tile_roof(k, r, pr, seg=3, rafters=.6)
    block_walls(k, r, pr, .45, openings={308: [win(1.0, 2.4), win(3.0, 4.2)], 220: [win(1.6, 2.9)]})
    # vent stack and roof units
    k.box((97.35, -202.75, 3.6), (.55, .55, 1.2), None, "stucco", skip="z", dens=.8)
    k.box((97.35, -202.75, 4.24), (.72, .72, .08), None, "tile_floor", trim="tile_end", lod=NEAR | MID)
    for x, y, s in ((89.6, -200.4, 1.0), (91.0, -201.5, .85)):
        roof_unit(k, x, y, 3.25, s)


def roof_unit(k, x, y, z, s):
    """Air-conditioning unit: louvred sides, fan grille on top."""
    f = Frame((0, 0), (.77, -.64))
    R = f.rot()
    T = lambda a, b, h: np.array([x, y, z]) + R @ np.array([a, b, h])
    k.box(T(0, 0, s * .03), (s * 1.02, s * 1.02, s * .1), R, "metal_dark", trim="dark", lod=NEAR | MID)
    k.box(T(0, 0, s * .52), (s, s, s * .92), R, "metal", skip="z", dens=.9)
    for i in range(4):
        a = i * math.pi / 2
        q = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
        for j in range(9):
            h = s * (.16 + j * .078)
            c = [np.array(p) for p in ((-s * .43, -s * .5 - .004, h), (s * .43, -s * .5 - .004, h), (s * .43, -s * .5 - .022, h + s * .05), (-s * .43, -s * .5 - .022, h + s * .05))]
            k.face([T(*(q @ p)) for p in c], "metal_dark", trim="dark", lod=NEAR)
    ring = np.linspace(0, 2 * math.pi, 17)[:-1]
    k.face([T(s * .40 * math.cos(t), s * .40 * math.sin(t), s * .985) for t in ring], "dark", dens=.5)
    for r in (.40, .30, .20, .10):
        k.tube([T(s * r * math.cos(t), s * r * math.sin(t), s * 1.0) for t in np.linspace(0, 2 * math.pi, 15)], .006, "metal", 4, NEAR, trim="metal")
    for t in (0, math.pi / 2):
        k.tube([T(-s * .42 * math.cos(t), -s * .42 * math.sin(t), s * 1.01), T(s * .42 * math.cos(t), s * .42 * math.sin(t), s * 1.01)], .009, "metal", 4, NEAR, trim="metal")


# ---------------------------------------------------------------- covered walk
OA, OD = np.array([69.2, -195.8]), np.array([.7172, -.6969])
walk = lambda t, inn=0.0: tuple(OA + OD * t + np.array([.697, .717]) * inn)


def walkway(k):
    a = [walk(0), walk(11.4), walk(11.4, 3.2), walk(0, 3.2)]
    sl = .10
    c = walk(5, 1.6)
    tile_roof(k, a, [tilted(2.47, *c, sl, 45)], rafters=.55, skip_fascia=(1,), ridges=False)
    b = [walk(11.4), walk(19.8), (84.65, -207.25), (78.62, -202.35)]
    c = walk(15.5, 0)
    tile_roof(k, b, [tilted(2.42, *c, .11, 224.3)], rafters=.5, skip_fascia=(1, 2, 3), ridges=False)
    ts = [.9, 4.4, 7.9, 11.2, 14.1, 17.0, 19.45]
    for i, t in enumerate(ts):
        p = walk(t, .32)
        post(k, *p, -1.2, 2.14, rot=-.77)
        if i + 1 < len(ts):
            q = walk(ts[i + 1], .32)
            k.beam((*p, 2.22), (*q, 2.22), .16, .22, "wood", lod=ALL, dens=.8)
        w = walk(t, 2.95 if t < 11.3 else 2.1)
        k.beam((*walk(t, .05), 2.40 if t > 11.3 else 2.52), (*w, 2.52 if t > 11.3 else 2.28), .10, .15, trim="wood", lod=NEAR)
        if t < 11.3:
            post(k, *walk(t, 2.9), -1.2, 2.0, rot=-.77)
    k.beam((*walk(.6, 2.9), 2.08), (*walk(11.2, 2.9), 2.08), .16, .2, "wood", dens=.7)
    fl = [walk(0, .05), walk(19.8, .05), (84.7, -207.2), (78.7, -202.3), walk(11.0, 3.1), walk(0, 3.1)]
    k.face([(*q, FLOOR) for q in fl], "tile_floor", lod=NEAR | MID, dens=.7)
    for i in (0, 4, 5):
        f = Frame(fl[i], fl[(i + 1) % 6])
        k.face([f.at(0, -1.5), f.at(f.len, -1.5), f.at(f.len, FLOOR), f.at(0, FLOOR)], "foundation", lod=NEAR | MID, dens=.3)


# ---------------------------------------------------------------- tower
def tower():
    """Built in its own axes: x to the south-east, y to the north-east."""
    k = Kit(7)
    setup(k)
    x0, x1, y0, y1 = -2.75, 2.75, -2.5, 2.6
    F1, F2, F3, EAVE = 2.75, 5.45, 8.15, 10.86
    ring = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    # ground floor, larger than the tower, with a tiled terrace on top
    gx0, gy0 = -4.6, -3.9
    g = [(gx0, gy0), (x1, gy0), (x1, y1 + .02), (gx0, y1 + .02)]
    sw = [O(1.65, 2.6, FLOOR, 2.2, door("door_panel")), O(5.85, 6.8, 1.35, 2.05, niche(), sill="tile_floor")]
    f = k.wall(g[0], g[1], 0, F1 + .02, "stucco", sw)
    for s, zs in ((1.35, (.5, .95, 1.4, 1.85, 2.3)), (2.92, (.5, .95, 1.4, 1.85, 2.3)), (5.55, (.8, 1.3, 1.8, 2.25)), (7.1, (.8, 1.3, 1.8, 2.25))):
        for i, z in enumerate(zs):
            deco(k, f, s, z, i + int(s * 3))
    deco(k, f, 4.3, 1.95, 7, .34)
    a = [O(1.0, 2.3, 1.0, 2.1, window(2, 2))]
    for i, op in ((1, []), (2, []), (3, a)):
        q = k.wall(g[i], g[(i + 1) % 4], 0, F1 + .02, "stucco", op)
    for i in range(4):
        q = Frame(g[i], g[(i + 1) % 4])
        k.face([q.at(0, -2.5, .02), q.at(q.len, -2.5, .02), q.at(q.len, .06, .02), q.at(0, .06, .02)], "foundation", dens=.3)
    k.face([(x, y, F1) for x, y in g], "tile_floor", dens=.4)
    # stepped white parapet with orange face tiles
    f = Frame(g[0], g[1])
    for s0, s1, z in ((0, 3.55, 3.42), (3.55, 4.25, 3.06)):
        k.wall(f.at(s0, 0)[:2], f.at(s1, 0)[:2], F1 - .05, z, "stucco")
        k.wall(f.at(s1, 0, -.24)[:2], f.at(s0, 0, -.24)[:2], F1 - .05, z, "stucco", dens=.6)
        k.box(f.at((s0 + s1) / 2, z + .02, -.12), (s1 - s0 + .04, .32, .06), f.rot(), "tile_floor", dens=.8)
        k.wall(f.at(s1, 0)[:2], f.at(s1, 0, -.24)[:2], F1 - .05, z, "stucco", dens=.6)
    for s, z in ((.6, 3.2), (1.15, 2.98), (1.75, 3.2), (2.35, 2.98), (2.95, 3.2), (3.3, 2.98), (3.9, 2.92)):
        deco(k, f, s, z, 5, .14)
    k.tube([f.at(.95, 2.86, -.05), f.at(.95, 2.86, .09)], .035, "dark", 8, NEAR, trim="dark")
    f = Frame(g[3], g[0])
    k.wall(g[3], g[0], F1 - .05, 3.42, "stucco")
    k.wall(f.at(f.len, 0, -.24)[:2], f.at(0, 0, -.24)[:2], F1 - .05, 3.42, "stucco", dens=.6)
    k.box(f.at(f.len / 2, 3.44, -.12), (f.len + .02, .32, .06), f.rot(), "tile_floor", dens=.8)
    for i in range(6):
        deco(k, f, .6 + i * 1.05, 3.2 if i % 2 else 2.98, 5, .14)

    # shaft and cab: one wall per side, with the real window layout
    big = lambda a, b, z0, z1, c, r=1, g="glass_dark", t=None: O(a, b, z0, z1, window(c, r, g, transom=t, mw=.05, fw=.07), sill="wood", reveal=.17)
    south = [big(1.65, 4.0, 2.92, 4.78, 2, t=.62), big(1.5, 4.2, 6.1, 7.42, 4), big(1.3, 4.45, 9.0, 10.22, 4, g="glass_blind")]
    east = [big(1.2, 3.2, 5.35, 7.35, 3, t=.75, g="glass_sky"), big(.95, 3.6, 8.35, 10.25, 4, 3, g="glass_sky")]
    north = [big(1.4, 3.4, 5.5, 7.3, 3, 3, g="glass_sky"), big(.9, 3.5, 8.95, 10.2, 3, 2, g="glass_sky"), O(4.1, 4.95, F3 + .05, 10.15, door("door_panel"))]
    west = [big(.7, 2.55, 3.05, 4.75, 2, t=.6), O(3.15, 4.0, F1, 4.75, door("door_glass")), big(.6, 2.8, 6.05, 7.4, 3), O(3.3, 4.2, F2, 7.4, door("door_glass")),
            big(.3, 3.65, 8.95, 10.2, 3, g="glass_sky"), O(4.0, 4.8, F3, 10.15, door("door_panel"))]
    fr = [k.wall(ring[i], ring[(i + 1) % 4], F1 - .1, EAVE - .02, "stucco", op, dens=1.15) for i, op in enumerate((south, east, north, west))]
    S_, E_, N_, W_ = fr
    for s in (.75, 1.75, 2.75, 3.75, 4.75):
        deco(k, S_, s, 10.52, 0)
        deco(k, W_, s * .93, 10.52, 0)
    for s in (.75, 4.9):
        for i, z in enumerate((9.3, 9.75, 10.15)):
            deco(k, S_, s, z, 1)
        for i, z in enumerate((3.4, 3.95, 4.5, 5.0, 6.1, 6.65, 7.2, 7.7)):
            deco(k, S_, s, z, 2 + i % 3)
    for s in (.28, 2.95, 4.72):
        for i, z in enumerate((3.4, 3.95, 4.5, 6.1, 6.65, 7.2)):
            deco(k, W_, s, z, 2 + i % 3)

    # balconies: lower one on two sides, upper one on three
    bx, by, by1 = x0 - 1.22, y0 - 1.25, y1 + 1.18

    def deck(poly, z):
        k.face([(x, y, z) for x, y in poly], "board_deck", dens=.8, lod=NEAR | MID)
        k.face([(x, y, z - .05) for x, y in poly][::-1], "wood_under", dens=.5)
        for a, b in zip(poly, poly[1:] + poly[:1]):
            f = Frame(a, b)
            k.face([f.at(0, z - .05), f.at(f.len, z - .05), f.at(f.len, z), f.at(0, z)], "wood", trim="wood", lod=NEAR)

    low = [[(bx, by), (x1 + .1, by), (x1 + .1, y0), (bx, y0)], [(bx, y0), (x0, y0), (x0, y1), (bx, y1)]]
    for q in low:
        deck(q, F2)
    top = [[(bx, by), (x1 + .1, by), (x1 + .1, y0), (bx, y0)], [(bx, y0), (x0, y0), (x0, y1), (bx, y1)], [(bx, y1), (x1 + .05, y1), (x1 + .05, by1), (bx, by1)]]
    for q in top:
        deck(q, F3)
    for z, sides in ((F2, "sw"), (F3, "swn")):
        s = Frame((bx, by), (x1 + .1, by))
        w = Frame((bx, y1 if z == F2 else by1), (bx, by))
        balustrade(k, s, 0, s.len, z + .02, out=-.03)
        balustrade(k, w, 0, w.len, z + .02, out=-.03)
        e = Frame((x1 + .1, by), (x1 + .1, y0))
        balustrade(k, e, 0, e.len, z + .02, out=-.03)
        if z == F2:
            n = Frame((x0, y1), (bx, y1))
            balustrade(k, n, 0, n.len, z + .02, out=-.03)
        else:
            n = Frame((x1 + .05, by1), (bx, by1))
            balustrade(k, n, 0, n.len, z + .02, out=-.03)
            e = Frame((x1 + .05, y1), (x1 + .05, by1))
            balustrade(k, e, 0, e.len, z + .02, out=-.03)
        # carrying beams: joists with pyramid-cut ends over a long header
        for x in np.linspace(bx + .12, x1 - .1, 5):
            k.box((x, (by - .38 + y0) / 2, z - .16), (.19, y0 - by + .38, .21), None, "wood", skip="Yy", lod=NEAR | MID, dens=.9)
            tip = np.array([x, by - .38 - .09, z - .16])
            c = [np.array([x + a, by - .38, z - .16 + b]) for a, b in ((-.095, -.105), (.095, -.105), (.095, .105), (-.095, .105))]
            for i in range(4):
                k.face([c[i], c[(i + 1) % 4], tip], "wood", trim="wood", lod=NEAR | MID)
        for y in np.linspace(y0 + .3, y1 - .25, 5):
            k.box(((bx - .34 + x0) / 2, y, z - .16), (x0 - bx + .34, .19, .21), None, "wood", skip="X", lod=NEAR | MID, dens=.8)
        if z == F3:
            for x in np.linspace(x0 + .2, x1 - .1, 5):
                k.box((x, (by1 + .3 + y1) / 2, z - .16), (.19, by1 + .3 - y1, .21), None, "wood", skip="y", lod=NEAR | MID, dens=.7)
        k.beam((bx - .3, by + .1, z - .39), (x1 + .32, by + .1, z - .39), .17, .25, "wood", dens=1.0)
        k.beam((bx + .1, by - .3, z - .39), (bx + .1, y1 + .15, z - .39), .17, .25, "wood", dens=.9)
    for za, zb in ((F1, F2 - .5), (F2, F3 - .5)):
        for x in (bx + .1, -1.72, .42, x1 - .03):
            post(k, x, by + .1, za, zb, .19)
        for y in (y0 + .15, .4, y1 - .1):
            post(k, bx + .1, y, za, zb, .19)
    # sign on the lower balcony
    s = Frame((bx, by), (x1 + .1, by))
    w, h, z = 2.34, .62, F2 + .3
    c = s.len * .5
    k.box(s.at(c, z + h / 2, .045), (w + .06, .035, h + .06), s.rot(), "sign_blue", dens=.8)
    k.face([s.at(c - w / 2, z, .066), s.at(c + w / 2, z, .066), s.at(c + w / 2, z + h, .066), s.at(c - w / 2, z + h, .066)], f"img:sign_airport:{w}:{h}",
           uv=[(0, 0), (w, 0), (w, h), (0, h)], dens=2.6)

    # hipped tile roof with exposed rafters
    e = 3.5
    cy = (y0 + y1) / 2
    P = [plane_at(12.13, 0, cy, .335, d) for d in (180, 90, 0, 270)]
    rp = [(-e, cy - e), (e, cy - e), (e, cy + e), (-e, cy + e)]
    tile_roof(k, rp, P, rafters=.46, thick=.08, bake=True)
    k.box((0, cy, 12.2), (.3, .3, .16), None, "tile", trim="tile_end", lod=NEAR | MID)
    # radio masts
    for x, y, z0, h in ((-2.95, y1 + .55, 8.2, 4.7), (-1.9, by + .05, 8.2, 2.9), (bx + .1, .9, 8.2, 3.3)):
        k.tube([(x, y, z0), (x, y, z0 + h * .55), (x, y, z0 + h)], [.022, .018, .006], "metal", 6, NEAR | MID, trim="metal")
    for i in range(5):
        k.tube([(-3.25, y1 + .75 + i * .16, 9.05), (-2.65 - i * .04, y1 + .75 + i * .16, 9.05)], .008, "metal", 4, NEAR, trim="metal")
    k.tube([(-2.95, y1 + .55, 9.05), (-2.95, y1 + 1.45, 9.05)], .012, "metal", 5, NEAR, trim="metal")
    # lamps
    wall_lamp(k, Frame(g[0], g[1]), 3.35, 2.12, 30)
    wall_lamp(k, W_, 3.0, 4.95, 18)
    bench(k, -.2, gy0 - .42, FLOOR, math.pi)
    pot(k, -1.75, gy0 - .4, FLOOR, "glaze_red", .5, .27)
    pot(k, 2.9, gy0 - .75, FLOOR, "glaze_blue", .62, .22)
    flush_pots(k)
    return k


T0 = np.array([84.71, -202.21])
TA = math.radians(M["tower_axis_deg"])                 # compass direction of the tower's x axis
TR = np.array([[math.sin(TA), -math.cos(TA), 0], [math.cos(TA), math.sin(TA), 0], [0, 0, 1]])


# ---------------------------------------------------------------- Nature Center and patio
NC = [(56.2, -205.0), (72.2, -193.4), (67.8, -187.2), (51.6, -198.6)]


def nature_center(k):
    pl = [PL["NCnw"], PL["NCse"], PL["NCne"], PL["NCsw"]]
    tile_roof(k, NC, pl, rafters=.6, bake=True)
    P = np.array(Polygon(NC).buffer(-.55, join_style=2).exterior.coords[:-1])
    P = P if Polygon(P).exterior.is_ccw else P[::-1]
    fl = np.array(Polygon(NC).buffer(-.1, join_style=2).exterior.coords[:-1])
    fl = fl if Polygon(fl).exterior.is_ccw else fl[::-1]
    g = .30                                            # the ground is a little higher here
    k.face([(*q, g) for q in fl], "tile_floor", lod=NEAR | MID, dens=.55)
    for i in range(4):
        a, b = P[i], P[(i + 1) % 4]
        L = np.linalg.norm(b - a)
        m = 5 if L > 12 else 2
        zt = 2.72
        for j in range(m):
            q = a + (b - a) * j / m
            post(k, *q, -1.5, zt, .22, rot=.62)
            d = (b - a) / L
            for s in (1, -1):
                r = q + d * s * .1 if (s == 1 or j) else None
                if r is not None:
                    k.beam((*r, zt - .5), (*(q + d * s * .6), zt - .02), .1, .11, trim="wood", lod=NEAR)
        k.beam((*a, zt + .13), (*b, zt + .13), .18, .28, "wood", dens=.7)
        f = Frame(fl[i], fl[(i + 1) % 4])
        k.face([f.at(0, -2), f.at(f.len, -2), f.at(f.len, g), f.at(0, g)], "foundation", lod=NEAR | MID, dens=.3)
    for t in np.linspace(.08, .92, 6):                 # tie beams across
        a, b = P[0] + (P[1] - P[0]) * t, P[3] + (P[2] - P[3]) * t
        k.beam((*a, 2.98), (*b, 2.98), .14, .2, trim="wood", lod=NEAR | MID)
    curved(k, [(57.0, -198.2), (60.2, -195.0), (64.0, -193.2)], g, 1.95, mural="img:mural:6.6:1.95")
    curved(k, [(62.6, -200.6), (64.4, -198.6), (66.9, -197.4)], g, 1.9, tiles=True)
    curved(k, [(67.4, -193.6), (68.8, -191.6), (69.0, -189.4)], g, 1.7, tiles=True)
    # exhibit panels
    for x, y, az in ((58.8, -201.2, 40), (66.3, -191.6, 200), (61.6, -197.8, 130)):
        a = math.radians(az)
        d = np.array([math.cos(a), -math.sin(a)]) * .75
        for s in (1, -1):
            f = Frame(np.array([x, y]) - d * s, np.array([x, y]) + d * s)
            k.face([f.at(0, g + .55, .04), f.at(1.5, g + .55, .04), f.at(1.5, g + 1.75, .04), f.at(0, g + 1.75, .04)], "img:exhibit:1.5:1.2",
                   uv=[(0, 0), (1.5, 0), (1.5, 1.2), (0, 1.2)], lod=NEAR | MID, dens=1.3)
        for s in (.06, 1.44):
            k.box(f.at(s, g + .9), (.07, .07, 1.8), f.rot(), "wood", trim="wood", lod=NEAR)
    # white pylon with the name
    f = Frame((55.0, -204.9), (56.7, -203.65))
    c = f.at(f.len / 2, 0)
    k.box(c + Z * 1.45, (1.75, .42, 3.35), f.rot(), "stucco", skip="z")
    k.box(c - Z * 1.2, (1.75, .42, 2.0), f.rot(), "foundation", skip="zZ", dens=.3)
    s = 1.05
    for q in (f, Frame(f.at(f.len, 0)[:2], f.at(0, 0)[:2])):
        m = q.len / 2
        k.face([q.at(m - s / 2, 1.55, .215), q.at(m + s / 2, 1.55, .215), q.at(m + s / 2, 2.8, .215), q.at(m - s / 2, 2.8, .215)], "img:nature:1.05:1.25",
               uv=[(0, 0), (s, 0), (s, 1.25), (0, 1.25)], dens=2.2, lod=NEAR | MID)
    for t in (.25, .75):
        k.lights.append((*(P[0] + (P[1] - P[0]) * t + np.array([-2.2, 3.0])), 2.6, 22, (1.0, .78, .5), "ceiling"))


def spline(pts, n=14):
    p = np.asarray(pts, float)
    p = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out = []
    for i in range(1, len(p) - 2):
        for t in np.linspace(0, 1, n, endpoint=False):
            a, b, c, d = p[i - 1:i + 3]
            out.append(.5 * ((2 * b) + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3))
    return np.array(out + [p[-2]])


def curved(k, pts, z0, h, thick=.26, mural=None, tiles=False):
    """Low curved stucco wall with a rounded top."""
    c = spline(pts, 8)
    d = np.gradient(c, axis=0)
    d /= np.linalg.norm(d, axis=1)[:, None]
    n = np.column_stack([d[:, 1], -d[:, 0]])           # to the right of travel
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    for side in (1, -1):
        o = c + n * side * thick / 2
        isl = k.island(1.0)
        q = range(len(c) - 1)
        m = mural if mural and side == 1 else "stucco"
        for i in q:
            a, b = (i, i + 1) if side == 1 else (i + 1, i)
            ua, ub = (L[a], L[b]) if side == 1 else (L[-1] - L[a], L[-1] - L[b])
            w = 1.0 if not mural else float(mural.split(":")[2]) / L[-1]
            k.face([(*o[a], z0), (*o[b], z0), (*o[b], z0 + h), (*o[a], z0 + h)], m, isl=isl,
                   uv=[(ua * w, 0), (ub * w, 0), (ub * w, h), (ua * w, h)],
                   nrm=[(*(n[j] * side), 0) for j in (a, b, b, a)], lod=ALL)
            k.face([(*o[a], z0 - 1.6), (*o[b], z0 - 1.6), (*o[b], z0), (*o[a], z0)], "foundation", lod=NEAR | MID, dens=.25)
        if tiles and side == 1:
            for i in range(1, len(c) - 1, 3):
                f = Frame(o[i] - d[i] * .5, o[i] + d[i] * .5)
                deco(k, f, .5, z0 + (1.45 if i % 2 else .95), i)
    A, B = c + n * thick / 2, c - n * thick / 2
    k.face([(*q, z0 + h) for q in A[::1]] + [(*q, z0 + h) for q in B[::-1]], "stucco", dens=.6)
    for i, s in ((0, -1), (len(c) - 1, 1)):
        a, b = (B[i], A[i]) if s == -1 else (A[i], B[i])
        k.face([(*a, z0), (*b, z0), (*b, z0 + h), (*a, z0 + h)], "stucco", dens=.8)


def island_map(k):
    """Raised ceramic map of the island on a lumpy white stucco base."""
    q = [(59.6, -201.9), (61.6, -202.9), (63.4, -204.3), (64.8, -206.1), (67.2, -206.8), (70.9, -206.4), (71.7, -205.6), (69.4, -204.5), (67.2, -203.2), (64.6, -202.0), (61.5, -201.3)]
    c = Polygon(q).buffer(.55).buffer(-.35)
    r = np.array(c.exterior.segmentize(.35).coords[:-1])
    r = r if Polygon(r).exterior.is_ccw else r[::-1]
    g = .38
    ins = lambda d: np.array([p - nn * d for p, nn in zip(r, N)])
    t = np.roll(r, -1, 0) - np.roll(r, 1, 0)
    N = np.column_stack([t[:, 1], -t[:, 0]]) / np.linalg.norm(t, axis=1)[:, None]
    prof = [(.07, -1.4), (.07, -g + .02), (.07, .52), (.0, .60), (.0, .86), (.03, .93), (.08, .94), (.11, .90)]
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([r, r[:1]]), axis=0), axis=1))]
    for (d0, z0), (d1, z1) in zip(prof[:-1], prof[1:]):
        a, b, isl = ins(d0), ins(d1), k.island(1.0 if z0 > -1 else .25)
        for i in range(len(r)):
            j = (i + 1) % len(r)
            k.face([(*a[i], z0 + g), (*a[j], z0 + g), (*b[j], z1 + g), (*b[i], z1 + g)], "stucco_lump" if z0 > -1 else "foundation", isl=isl,
                   uv=[(L[i], z0), (L[i + 1], z0), (L[i + 1], z1 + (d1 - d0)), (L[i], z1 + (d1 - d0))], lod=ALL if z0 > -1 else NEAR | MID)
    top = ins(.10)
    # map picture runs along the long axis of the base
    ax = unit(np.array([71.3 - 59.8, -206.0 + 201.8]))
    ay = np.array([-ax[1], ax[0]])
    o = np.array([59.3, -201.9]) + ay * -2.6
    uv = np.column_stack([(top - o) @ ax, (top - o) @ ay])
    k.face([(*p, .90 + g) for p in top], "img:islandmap:13.2:5.2", uv=uv, dens=1.6)
    f = [Frame(r[i], r[(i + 1) % len(r)]) for i in range(0, len(r), 6)]
    for i, q in enumerate(f):
        deco(k, q, q.len / 2, g + .73, i, .2, out=.012)


def build():
    """Two objects that are placed at the same spot: each gets its own full-size texture."""
    a, b = Kit(3), Kit(4)
    for k in (a, b):
        setup(k)
    main_wing(a)
    cupola(a)
    arcade(a)
    south_wing(a)
    east_patio(a)
    north_rooms(a)
    f = Frame((87.65, -206.75), (87.65, -221.45))
    for s in (3.1, 8.8, 13.0):
        a.lights.append((*f.at(s, 2.3, .9), 22, (1.0, .76, .46), "ceiling"))
    nature_center(b)
    walkway(b)
    island_map(b)
    t = tower()
    b.merge(t, TR, (*T0, 0))
    for k in (a, b):
        flush_pots(k)
    return {"terminal": a, "tower": b}

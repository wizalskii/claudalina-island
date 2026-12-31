"""Smaller structures and props. They share one texture and are saved as separate objects."""
import math

import numpy as np

from kit import ALL, FAR, MID, NEAR, Z, Frame, Kit, plane_at, unit
from parts import *


def rect(c, w, d, deg):
    """Corner points of a w x d rectangle whose long axis points deg (counter-clockwise from east)."""
    a = math.radians(deg)
    u, v = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    return [tuple(np.array(c) + u * x * w / 2 + v * y * d / 2) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]


def gable(k, c, w, d, deg, zr, slope, wall, roof, over=.45, ops=(), dens=.8, tint=(1, 1, 1), z0=-3.0, cross=None):
    """Simple ridge-roofed building: ridge along w at height zr."""
    r = rect(c, w, d, deg)
    pl = [plane_at(zr, *c, slope, 90 - (deg + s)) for s in (90, -90)]
    P = np.array(r)
    f = lambda e, n: min(a * e + b * n + q for a, b, q in pl)
    a = math.radians(deg)
    u, v = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    c = np.array(c)
    for s in (1, -1):
        q = [c - u * w / 2 * s, c + u * w / 2 * s, c + u * w / 2 * s - v * d / 2 * s, c - u * w / 2 * s - v * d / 2 * s][::-1]
        q = [(*p, f(*p)) for p in q]
        k.face(q, roof, dens=dens * .8)
        k.face([(x, y, z - .10) for x, y, z in q][::-1], "wood_under", lod=NEAR | MID, dens=.25)
        e0, e1 = (c + u * w / 2 * s - v * d / 2 * s), (c - u * w / 2 * s - v * d / 2 * s)
        k.face([(*e1, f(*e1) - .10), (*e0, f(*e0) - .10), (*e0, f(*e0)), (*e1, f(*e1))], "white_paint", dens=.6)
        k.tube([(*(e1 - v * s * .05), f(*e1) - .07), (*(e0 - v * s * .05), f(*e0) - .07)], .055, "metal", 6, NEAR, trim="metal")
        g0, g1, gr = c + u * w / 2 * s - v * d / 2 * s, c + u * w / 2 * s + v * d / 2 * s, c + u * w / 2 * s
        for A, B in ((g0, gr), (gr, g1)):
            k.face([(*A, f(*A) - .16), (*B, f(*B) - .16), (*B, f(*B)), (*A, f(*A))], "white_paint", dens=.6)
    k.beam((*(c - u * w / 2), zr + .01), (*(c + u * w / 2), zr + .01), .28, .05, roof, dens=.5)
    walls = block_walls(k, r, pl, over, z0=z0, openings=dict(ops), mat=wall, drop=.10, dens=dens, tint=tint)
    return walls


def az(deg):
    return (90 - deg) % 360


def build():
    k = Kit(33)
    setup(k)
    G = {}                                              # group name -> anchor (E, N)

    def grp(name, e, n):
        k.grp = len(G) + 1
        G[name] = (e, n)

    win = lambda a, b, c=2, z0=1.0, z1=2.1: O(a, b, z0, z1, window(c, 1, frame="white_paint", fw=.05), sill="white_paint")
    # workshop beside the hangar
    grp("workshop", 99.23, -334.81)
    d = 64.0
    gable(k, (99.23, -334.81), 18.93, 9.48, d, 4.52, .30, "stucco", "shingle", .55, z0=-3.2, ops={
        az(d - 90): [win(1.4, 2.8), O(4.0, 4.95, .1, 2.15, door("door_panel")), win(6.4, 8.2), win(10.2, 12.0), win(14.0, 15.8)],
        az(d + 90): [win(1.6, 3.2), win(5.2, 6.8), O(8.3, 11.0, .1, 2.5, door("roller", handle=False)), win(13.2, 15.4)],
        az(d): [win(1.6, 3.0), win(5.2, 6.6)], az(d + 180): [win(3.2, 5.0)]}, tint=(1.0, .97, .90))
    a = math.radians(d)
    u, v = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    c = np.array([99.23, -334.81])
    x0 = c + u * 1.1 - v * 4.9                           # small cross gable over the entrance side
    pl = [plane_at(4.42, *(c + u * 1.1), .25, 90 - (d + s)) for s in (0, 180)]
    f = lambda p: min(q[0] * p[0] + q[1] * p[1] + q[2] for q in pl)
    for s in (1, -1):
        q = [c + u * 1.1 - v * 1.0, x0, x0 + u * 2.3 * s, c + u * (1.1 + 2.3 * s) - v * 2.4]
        q = [(*p, f(p)) for p in (q if s == 1 else q[::-1])]
        k.face(q, "shingle", dens=.65)
    g0, g1 = x0 - u * 2.3, x0 + u * 2.3
    k.face([(*g0, 3.05), (*g1, 3.05), (*g1, f(g1)), (*x0, f(x0)), (*g0, f(g0))], "stucco", dens=.7, tint=(1.0, .97, .90))
    k.face([(*(g0 + v * .35), 3.05), (*(g1 + v * .35), 3.05), (*g1, 3.05), (*g0, 3.05)], "wood_under", dens=.3)

    grp("ne_building", 159.62, -123.58)
    d = 21.0
    gable(k, (159.62, -123.58), 15.78, 8.75, d, 3.71, .236, "siding", "roof_tan", .40, z0=-4.2, ops={
        az(d - 90): [win(1.2, 2.8), O(4.2, 5.15, .1, 2.15, door("door_panel", "white_paint")), win(6.6, 8.4), win(11.0, 12.6)],
        az(d + 90): [win(1.4, 3.0), win(5.6, 7.2), O(9.0, 9.95, .1, 2.15, door("door_panel", "white_paint")), win(11.6, 13.2)],
        az(d): [win(1.6, 3.0), win(4.9, 6.3)], az(d + 180): [win(3.0, 4.8)]})
    grp("shed_slope", 125.87, -161.80)
    d = 102.0
    gable(k, (125.87, -161.80), 4.4, 6.0, d, 3.33, .36, "siding", "roof_tan", .25, z0=-3.4,
          ops={az(d + 90): [O(1.6, 3.6, .05, 2.05, door("roller", handle=False))], az(d - 90): [win(1.8, 3.0)]}, tint=(.86, .88, .84))
    grp("plant_box", 100.19, -187.99)
    q = rect((100.19, -187.99), 3.5, 2.4, 37)
    for i in range(4):
        w = k.wall(q[i], q[(i + 1) % 4], 0, 1.80, "louvre" if i in (0, 2) else "ribbed", dens=.8, tint=(.8, .82, .8))
        k.face([w.at(0, -2.4), w.at(w.len, -2.4), w.at(w.len, 0), w.at(0, 0)], "foundation", dens=.3)
    k.face([(*p, 1.8) for p in q], "metal", dens=.5)
    grp("leanto", 87.9, -332.0)
    q = rect((87.9, -332.0), 3.5, 3.2, 86.3)
    zz = [2.95, 2.95, 2.65, 2.65]
    zt = lambda p: 2.8 + .10 * (87.9 - p[0])
    for i in range(4):
        A, B = q[i], q[(i + 1) % 4]
        L = math.dist(A, B)
        ops = [O(.8, 1.75, .05, 2.05, door("door", "white_paint"))] if i == 1 else []
        w = k.wall(A, B, 0, [(0, zt(A)), (L, zt(B))], "ribbed", ops, dens=.8)
        k.face([w.at(0, -2.6), w.at(w.len, -2.6), w.at(w.len, 0), w.at(0, 0)], "foundation", dens=.3)
    q2 = rect((87.9, -332.0), 3.9, 3.6, 86.3)
    k.face([(*p, zt(p) + .06) for p in q2], "roof_white", dens=.6)
    k.face([(*p, zt(p)) for p in q2][::-1], "wood_under", dens=.25, lod=NEAR | MID)
    for i in range(4):
        A, B = q2[i], q2[(i + 1) % 4]
        k.face([(*A, zt(A)), (*B, zt(B)), (*B, zt(B) + .06), (*A, zt(A) + .06)], "white_paint", trim="white", lod=NEAR | MID)

    grp("tank", 50.7, -333.8)
    tank(k, np.array([50.7, -333.8]), 4.18, 5.25)
    grp("shelter", -240.98, 232.37)
    shelter(k, np.array([-240.98, 232.37]), 17.5)
    grp("flagpole", 68.8, -220.4)
    flagpole(k, np.array([68.8, -220.4]))
    grp("utility_pole", 92.2, -311.4)
    P = np.array([92.2, -311.4])
    k.tube([(*P, -2.5), (*P, 9.1)], [.15, .11], "bare_wood", 10, ALL, dens=.6, caps=True)
    k.box((*P, 8.55), (2.3, .11, .12), None, "bare_wood", dens=.6, lod=NEAR | MID)
    for x in (-1.0, -.45, .45, 1.0):
        k.tube([(P[0] + x, P[1], 8.60), (P[0] + x, P[1], 8.78)], [.045, .03], "glaze_blue", 8, NEAR, dens=.4, caps=True)
    grp("gate", 52.5, -183.0)
    gateway(k, np.array([52.5, -183.0]), math.radians(35.1))
    # ---- props, each at its own spot well away from everything
    spot = [900.0]

    def prop(name):
        spot[0] += 14
        grp(name, spot[0], 0.0)
        return np.array([spot[0], 0.0])

    p = prop("fence")                                    # rustic post and two rails, 2.4 m
    r = k.rng
    for x in (-1.2,):
        k.tube([(p[0] + x, p[1], -.9), (p[0] + x + .02, p[1], .5), (p[0] + x, p[1] + .01, 1.12)], [.095, .085, .078], "bare_wood", 9, ALL, dens=1.2, caps=True)
    for z in (.42, .88):
        k.tube([(p[0] - 1.32, p[1] + .02, z + r.normal(0, .02)), (p[0], p[1] + r.normal(0, .02), z), (p[0] + 1.32, p[1] - .02, z + r.normal(0, .02))], [.055, .062, .052], "bare_wood", 8, ALL, dens=1.2, caps=True)
    p = prop("fence_end")
    k.tube([(*p, -.9), (*p, .5), (*p, 1.12)], [.095, .085, .078], "bare_wood", 9, ALL, dens=1.2, caps=True)
    p = prop("rocks")                                    # 2.2 m of garden edging
    for i in range(9):
        rock(k, np.array([p[0] - 1.0 + i * .25 + r.normal(0, .03), p[1] + r.normal(0, .05), .08]), r.uniform(.14, .24))
    for i in range(5):
        rock(k, np.array([p[0] - .8 + i * .42 + r.normal(0, .05), p[1] + r.normal(0, .04), .30]), r.uniform(.11, .18))
    p = prop("marker")                                   # segmented-circle panel
    for s in (1, -1):
        q = [(p[0] - .82, p[1] - .46 * s, .04), (p[0] + .82, p[1] - .46 * s, .04), (p[0] + .82, p[1], .46), (p[0] - .82, p[1], .46)]
        k.face(q if s == 1 else q[::-1], "white_paint", dens=.9)
    for s in (1, -1):
        q = [(p[0] + .82 * s, p[1] - .46, .04), (p[0] + .82 * s, p[1] + .46, .04), (p[0] + .82 * s, p[1], .46)]
        k.face(q if s == 1 else q[::-1], "white_paint", dens=.6)
        k.face([(p[0] - .82, p[1] - .46 * s, -.6), (p[0] + .82, p[1] - .46 * s, -.6), (p[0] + .82, p[1] - .46 * s, .04), (p[0] - .82, p[1] - .46 * s, .04)][::s], "foundation", dens=.3)
        k.face([(p[0] + .82 * s, p[1] - .46, -.6), (p[0] + .82 * s, p[1] + .46, -.6), (p[0] + .82 * s, p[1] + .46, .04), (p[0] + .82 * s, p[1] - .46, .04)][::s], "foundation", dens=.3)
    for name in ("edge_light", "end_light"):
        p = prop(name)
        k.tube([(*p, -.15), (*p, .03)], .13, "concrete", 12, NEAR, dens=.8, caps=True)
        k.tube([(*p, .03), (*p, .26)], .025, "marker_yellow", 8, NEAR | MID, dens=.8)
        k.tube([(*p, .26), (*p, .32)], [.055, .065], "metal_dark", 10, NEAR | MID, dens=.8)
        lens = [(.058, .32), (.062, .37), (.045, .43), (.012, .455)]
        if name == "edge_light":
            k.tube([(*p, z) for _, z in lens], [r for r, _ in lens], "lens_clear", 10, NEAR | MID, dens=1.2)
            continue
        c = [(math.cos(math.pi * i / 5), math.sin(math.pi * i / 5)) for i in range(11)]
        for i in range(10):                              # green toward landing aircraft (south as modelled), red toward the runway
            for (r0, z0), (r1, z1) in zip(lens, lens[1:]):
                q = [(p[0] + r * x, p[1] + r * y, z) for (x, y), r, z in ((c[i], r0, z0), (c[i + 1], r0, z0), (c[i + 1], r1, z1), (c[i], r1, z1))]
                k.face(q, "lens_red" if i < 5 else "lens_green", lod=NEAR | MID, dens=1.2)
    p = prop("slope_unit")                               # pulsating slope light as filmed in 2026: orange box and dark projector on thin legs; front is south
    x, y = p
    k.box((x, y, .64), (.48, .60, .48), None, "marker_orange", dens=1.6)
    k.box((x, y - .33, .872), (.52, .12, .025), None, "marker_orange", dens=1.2)
    k.box((x, y - .303, .62), (.36, .014, .30), None, "metal_dark", dens=1.0, skip="Y")
    k.box((x + .45, y - .02, .61), (.40, .56, .31), None, "metal_dark", dens=1.2)
    k.tube([(x + .45, y - .29, .63), (x + .45, y - .345, .63)], .105, "lens_clear", 14, NEAR | MID, dens=1.6, caps=True)
    for a, b in ((-.20, -.25), (-.20, .25), (.20, -.25), (.20, .25), (.58, -.22), (.58, .20)):
        k.tube([(x + a * 1.12, y + b * 1.12, -.25), (x + a, y + b, .46)], .016, "marker_orange", 6, NEAR | MID, dens=.6)
    k.tube([(x + .63, y, .66), (x + .76, y, .67), (x + .84, y, .58), (x + .86, y, .30), (x + .84, y, -.12)], .032, "metal_dark", 8, NEAR | MID, dens=.6)
    k.box((x + .80, y, .02), (.26, .22, .16), None, "metal_dark", dens=.8, lod=NEAR | MID)
    p = prop("picnic")
    k.box((*p, .74), (1.8, .76, .05), None, "wood", trim="wood")
    for y in (-.68, .68):
        k.box((p[0], p[1] + y, .44), (1.8, .26, .05), None, "wood", trim="wood")
    for x in (-.6, .6):
        k.box((p[0] + x, p[1], .42), (.07, 1.5, .08), None, "wood", trim="wood", lod=NEAR)
        for s in (-1, 1):
            k.beam((p[0] + x, p[1] + s * .62, -.1), (p[0] + x, p[1] + s * .2, .72), .05, .09, trim="wood", lod=NEAR)
    p = prop("tiedown")                                  # chain ring set in concrete
    k.tube([(*p, -.08), (*p, .012)], .14, "concrete", 12, NEAR, dens=.8, caps=True)
    k.tube([(p[0] + .05 * math.cos(t), p[1] + .05 * math.sin(t), .018 + .012 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 9)], .008, "metal_dark", 5, NEAR, trim="dark")
    flush_pots(k)
    k.groups = G
    return {"outbuildings": k}


def rock(k, c, r):
    """Rounded field stone."""
    g = k.rng
    n, m = 7, 4
    w = 1 + g.normal(0, .13, (m + 1, n))
    sq = np.array([g.uniform(.9, 1.35), g.uniform(.8, 1.1), g.uniform(.65, .9)])
    th = g.uniform(0, 3.14)
    R = np.array([[math.cos(th), -math.sin(th), 0], [math.sin(th), math.cos(th), 0], [0, 0, 1]])
    P = np.zeros((m + 1, n + 1, 3))
    for i in range(m + 1):
        a = math.pi * i / m
        for j in range(n + 1):
            b = 2 * math.pi * j / n
            s = w[i, j % n] if 0 < i < m else 1
            P[i, j] = R @ (np.array([math.sin(a) * math.cos(b), math.sin(a) * math.sin(b), -math.cos(a)]) * sq * r * s)
    isl = k.island(.9)
    T, N, U = [], [], []
    for i in range(m):
        for j in range(n):
            for t in ([(i, j), (i, j + 1), (i + 1, j + 1)], [(i, j), (i + 1, j + 1), (i + 1, j)]):
                q = np.array([P[a, b] for a, b in t])
                if np.linalg.norm(np.cross(q[1] - q[0], q[2] - q[0])) < 1e-7:
                    continue
                T.append(q + c)
                N.append([unit(P[a, b] / sq) for a, b in t])
                U.append([(b / n * 5 * r, a / m * 3 * r) for a, b in t])
    k.add(np.array(T), np.array(N), np.array(U), "stone_loose", isl, NEAR | MID)


def tank(k, c, r, h):
    n = 40
    t = np.linspace(0, 2 * math.pi, n + 1)
    ring = np.column_stack([np.cos(t), np.sin(t)])
    for z0, z1, m, d in ((-3.4, 0, "foundation", .3), (0, h, "tank_green", .8)):
        isl = k.island(d)
        for i in range(n):
            a, b = c + ring[i] * r, c + ring[i + 1] * r
            u0, u1 = t[i] * r, t[i + 1] * r
            k.face([(*a, z0), (*b, z0), (*b, z1), (*a, z1)], m, isl=isl, uv=[(u0, z0), (u1, z0), (u1, z1), (u0, z1)],
                   nrm=[(*ring[i], 0), (*ring[i + 1], 0), (*ring[i + 1], 0), (*ring[i], 0)])
    isl = k.island(.45)
    for i in range(n):                                   # shallow cone roof
        a, b = c + ring[i] * r, c + ring[i + 1] * r
        k.face([(*a, h), (*b, h), (*c, h + .35)], "tank_green", isl=isl, uv=[tuple(ring[i] * r), tuple(ring[i + 1] * r), (0, 0)])
    for z in (h + .55, h + 1.05):
        k.tube([(*(c + q * (r - .06)), z) for q in ring[::2]], .022, "metal", 5, NEAR | MID, trim="metal")
    for q in ring[:-1:4]:
        k.tube([(*(c + q * (r - .06)), h - .02), (*(c + q * (r - .06)), h + 1.08)], .024, "metal", 5, NEAR | MID, trim="metal")
    a = math.radians(38)                                 # white level board and ladder on the apron side
    d, s = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    f = Frame(c + d * r + s * .5, c + d * r - s * .5)
    k.box((*(c + d * (r + .05)), h / 2 + .1), (.20, .05, h - .3), Frame((0, 0), tuple(-s)).rot(), "white_paint", dens=.7)
    b = c + np.array([math.cos(a + .5), math.sin(a + .5)]) * (r + .16)
    e = np.array([-math.sin(a + .5), math.cos(a + .5)])
    for g in (-.2, .2):
        k.tube([(*(b + e * g), .5), (*(b + e * g), h + 1.05)], .022, "metal", 5, NEAR | MID, trim="metal")
    for z in np.arange(.8, h + .3, .3):
        k.tube([(*(b - e * .2), z), (*(b + e * .2), z)], .014, "metal", 5, NEAR, trim="metal")
    k.tube([(*(c + d * (r + .1) + s * 1.6), -.5), (*(c + d * (r + .1) + s * 1.6), .55), (*(c + d * (r - .1) + s * 1.6), .75)], .10, "metal_dark", 8, NEAR | MID, dens=.6)


def shelter(k, c, deg):
    q = rect(c, 3.0, 3.6, deg)
    for p in q:
        post(k, *p, -1.6, 2.35, .16, rot=math.radians(deg))
    r = rect(c, 3.9, 4.4, deg)
    a = math.radians(deg)
    u = np.array([math.cos(a), math.sin(a)])
    v = np.array([-u[1], u[0]])
    z = lambda p: 2.98 - .44 * abs((np.array(p) - c) @ u)
    for s in (1, -1):
        A = [c - v * 2.2 * s, c + v * 2.2 * s, c + v * 2.2 * s - u * 1.95 * s * -1, c - v * 2.2 * s - u * 1.95 * s * -1]
        A = [(*p, z(p)) for p in A]
        A = A if np.cross(np.array(A[1]) - A[0], np.array(A[2]) - A[0])[2] > 0 else A[::-1]
        k.face(A, "board_deck", dens=.7)
        k.face([(x, y, h - .06) for x, y, h in A][::-1], "wood_under", dens=.4)
    for i in range(4):
        k.beam((*q[i], 2.32), (*q[(i + 1) % 4], 2.32), .10, .16, trim="wood", lod=NEAR | MID)
    bench(k, *c, 0, a)


def gateway(k, c, a):
    """Timber gateway from the apron to the Nature Center, with its hanging sign."""
    u, v = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])      # v points to the apron
    R = np.array([[u[0], v[0], 0], [u[1], v[1], 0], [0, 0, 1]])
    for s in (-1, 1):
        post(k, *(c + u * 1.62 * s), -1.6, 2.84, .23, rot=a, foot=False)
    k.beam((*(c - u * 1.92), 2.93), (*(c + u * 1.92), 2.93), .25, .20, "wood", dens=.8)
    for y in (1, -1):                                    # sign, readable from both sides
        f = Frame(c + u * 1.33 * y + v * .028 * y, c - u * 1.33 * y + v * .028 * y)
        k.face([f.at(0, 2.37), f.at(2.66, 2.37), f.at(2.66, 2.66), f.at(0, 2.66)], "img:gate_sign:2.66:0.29", uv=[(0, 0), (2.66, 0), (2.66, .29), (0, .29)], dens=2.0)
    k.box((*c, 2.515), (2.67, .05, .30), R, "wood", skip="yY", trim="wood", lod=NEAR | MID)
    for s in (-1.05, 1.05):
        k.tube([(*(c + u * s), 2.65), (*(c + u * s), 2.84)], .010, "metal_dark", 5, NEAR, trim="dark")
    q = c - u * 1.62 + v * .125                          # landing-fee notice, to the right when coming from the apron
    f = Frame(q + u * .14, q - u * .14)
    k.box((*(q + v * .006), 1.48), (.29, .012, .43), R, "white_paint", trim="white", lod=NEAR | MID)
    k.face([f.at(0, 1.27, .016), f.at(.28, 1.27, .016), f.at(.28, 1.69, .016), f.at(0, 1.69, .016)], "img:fee_sign:0.28:0.42", uv=[(0, 0), (.28, 0), (.28, .42), (0, .42)], dens=2.6, lod=NEAR | MID)
    q = c + u * 1.62 + v * .20                           # fire extinguisher
    k.tube([(*q, .76), (*q, .80), (*q, 1.08), (*q, 1.14), (*q, 1.17)], [.05, .07, .07, .035, .02], "glaze_red", 10, NEAR | MID, dens=1.0, caps=True)
    k.tube([(*(q + v * .02), 1.15), (*(q + v * .09), .98)], .012, "dark", 5, NEAR, trim="dark")
    for s in (-1, 1):                                    # low plastered pedestals with wall tiles
        b = c + u * 1.10 * s - v * .30
        k.box((*b, .02), (.62, .44, .84), R, "stucco", skip="z", dens=.9)
        k.box((*b, .455), (.68, .50, .05), R, "tile_floor", dens=.9, lod=NEAR | MID)
        for y in (1, -1):
            f = Frame(b + u * .31 * y + v * .22 * y, b - u * .31 * y + v * .22 * y)
            for i, x in enumerate((.12, .30)):
                deco(k, f, .46, x, i + 2, .13, out=.004)
    b = c + u * 2.55 + v * .15                           # boulder with a bronze plaque
    rock(k, np.array([*b, .22]), .50)
    rock(k, np.array([*(b + u * .75 - v * .2), .10]), .28)
    rock(k, np.array([*(c - u * 3.1 - v * .3), .10]), .30)
    rock(k, np.array([*(c - u * 5.2 - v * .5), .16]), .46)
    k.box((*(b + v * .66 - u * .02), .34), (.40, .05, .30), R, "metal_dark", dens=1.0, lod=NEAR | MID)


def flagpole(k, c):
    k.tube([(*c, -1), (*c, .25)], .28, "concrete", 14, NEAR | MID, dens=.6, caps=True)
    k.tube([(*c, .2), (*c, 8), (*c, 16.2)], [.085, .065, .035], "white_paint", 10, ALL, dens=.5)
    k.tube([(*c, 16.18), (*c, 16.26), (*c, 16.36), (*c, 16.42)], [.02, .09, .08, .01], "brass", 10, NEAR | MID, dens=.8)
    w, h, z1 = 2.9, 1.55, 15.95                          # flag in a light westerly
    n = 14
    P = lambda s, t: np.array([c[0] + .06 + s * w * .94, c[1] - .10 * math.sin(s * 7.5 - t * .8) * (.25 + s) - s * .35, z1 - t * h - .16 * s * s - .05 * math.sin(s * 6 + 1)])
    gap = np.array([0, .006, 0])                         # keep the two sides apart so neither shades the other
    for side in (1, -1):
        isl = k.island(1.6)
        for i in range(n):
            a, b = i / n, (i + 1) / n
            q = [p - gap * side for p in (P(a, 1), P(b, 1), P(b, 0), P(a, 0))]
            uv = [(a * w, 0), (b * w, 0), (b * w, h), (a * w, h)]
            k.face(q if side == 1 else q[::-1], f"img:flag:{w}:{h}", isl=isl, uv=uv if side == 1 else uv[::-1], lod=ALL)

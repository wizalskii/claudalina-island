"""Runway, taxiway, apron, parking and ground textures for KAVX.

Each sheet is a one-off texture, so no crack, stain or tire mark repeats anywhere.
    python build/pavement.py AERIAL.npz CC0DIR TMPDIR PACKDIR TEXCONV [sheet numbers | names]
"""
import glob
import math
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union

import site_plan as site
from paint import Canvas, bridge, smooth
from site_plan import HALF, centre
from surfaces import GRAVEL, OLD, Look, asphalt, concrete, dirt, distance, pin

M = site.M["runway"]
LANE, SLAB, FIRST = M["lane_width"], M["slab_length"], -35.6
PX, PC, PG = .0203125, .0325, 1052 / 4096               # meters per pixel: runway, apron, ground
WHITE, BLACK, YELLOW, OLDYELLOW = (208, 207, 200), (54, 54, 53), (196, 150, 46), (180, 148, 78)

TWO = .88                                                # the real 22 is 18.3 m tall and touches the edge lines; drawn a little smaller on request

# name: (first column, first row, width, height, meters per pixel) on an endless pixel grid
SHEETS = {f"rwy_{i:02d}": (-1969 + i * 4096, -920, 4096, 2048, PX) for i in range(12)}
SHEETS |= {f"twy_{i:02d}": (-1969 + i * 4096, 1128, 4096, 1024, PX) for i in range(12)}
SHEETS |= {n: (round(s / PC) // 4 * 4, round(t / PC) // 4 * 4, 4096, 4096, PC) for n, s, t in
           (("west", 228.0, 41.0), ("east", 432.0, 41.0), ("hangar", 283.0, 236.0), ("apron", 316.0, 118.0))}
SHEETS["ground"] = (round(-64 / PG), round(-114 / PG), 4096, 2048, PG)


def bounds(name):
    a, b, w, h, px = SHEETS[name]
    return a * px, b * px, (a + w) * px, (b + h) * px    # s0, t0, s1, t1


CORE = ("west", "east", "hangar", "apron")               # drawing order


def inner(name):
    """A core sheet without its outermost 1.2 m, except beside the taxiway, where it has to meet the taxiway sheets."""
    s0, t0, s1, t1 = bounds(name)
    return box(s0 + 1.2, t0 + (.05 if t0 < 42 else 1.2), s1 - 1.2, t1 - 1.2)


FINE = site.FINE.difference(box(-60, 0, 238, 47)).difference(box(553, 0, 1000, 47)).intersection(unary_union([inner(n) for n in CORE]))


# ---------------------------------------------------------------- paint
def two(x0, w=6.1, h=18.3):
    """Stretched numeral 2: x to the pilot's right, y away from the pilot."""
    p = [(.45, 4.55), (.62, 5.35), (1.5, 5.62), (4.6, 5.62), (5.45, 5.15), (5.55, 4.2), (5.2, 3.35), (.9, 1.35), (.52, .95)]
    g = LineString(p).buffer(.48, cap_style=2, join_style=1).union(box(.0, 0, 6.1, 1.0)).intersection(box(0, 0, 6.1, 6.1))
    return affinity.translate(affinity.scale(g, w / 6.1, h / 6.1, origin=(0, 0)), x0, 0)


def markings():
    """Runway paint as polygons in (s, t): white, yellow and black."""
    white, yellow, black = [], [], []
    for a, b in M["threshold_bars"]:
        c = centre((a + b) / 2)
        white.append(box(a, c - 9.2, b, c + 9.2))
    st = M["centre_stripes"]
    for i in range(st["count"]):
        a = st["first"] + i * st["period"]
        c0, c1 = centre(a), centre(a + st["length"])
        white.append(Polygon([(a, c0 - .16), (a + st["length"], c1 - .16), (a + st["length"], c1 + .16), (a, c0 + .16)]))
    white += [box(3.25, -.30, 16.1, 1.30).union(box(7.2, -4.8, 10.3, 3.0)).union(Polygon([(21.6, -1.0), (21.6, .55), (18.6, .55), (10.3, -3.55), (7.2, -4.8), (10.0, -4.8)]))]
    q = TWO                                              # 22, read when landing the other way
    for x in (.215 - q * 2.435 - q * 6.1, .215 + q * 2.435):
        white.append(affinity.affine_transform(two(x, q * 6.1, q * 18.3), [0, -1, -1, 0, 904.2, 0]))
    for tip, d in ((-7.9, -1), (914.6, 1)):              # chevrons
        for t in (-7.8, -.85, 5.9):
            t += centre(tip) - centre(0)
            for q in (-1, 1):
                yellow.append(Polygon([(tip, t - .10 * q), (tip + d * 2.3, t - .10 * q), (tip + d * 13.6, t + 1.45 * q), (tip + d * 13.6, t + 2.35 * q), (tip + d * .1, t + .42 * q)]))
    for q in (-1, 1):                                    # edge stripes with a black inner border
        f = lambda s, d: (s, centre(s) + q * d)
        white.append(Polygon([f(-2.9, 8.79), f(910.2, 8.79), f(910.2, 9.21), f(-2.9, 9.21)]))
        black.append(Polygon([f(-2.9, 8.62), f(910.2, 8.62), f(910.2, 8.80), f(-2.9, 8.80)]))
    black += [g.buffer(.15, join_style=2) for g in white[:-2]]
    return white, yellow, black


def taxi_markings():
    """Yellow center line and hold-short lines, with their black backing."""
    y, b = [], []
    c = LineString([(-17.3, 37.0), (100, 37.1), (500, 37.25), (850, 37.45), (928.5, 36.5)])
    y.append(c.buffer(.075, cap_style=2))
    for s0, s1, t0 in ((-35.4, -17.2, 30.35), (274.9, 290.9, 30.9), (497.0, 511.0, 30.9), (929.2, 939.1, 28.7)):
        u = .305
        b.append(box(s0, t0 - .12, s1, t0 + 7 * u + .12))
        for i in (0, 2):                                 # dashes on the runway side
            x = s0 + .3
            while x < s1 - .4:
                y.append(box(x, t0 + i * u, min(x + .92, s1), t0 + (i + 1) * u))
                x += 1.84
        for i in (4, 6):                                 # solid lines on the taxiway side
            y.append(box(s0, t0 + i * u, s1, t0 + (i + 1) * u))
    return y, b


# ---------------------------------------------------------------- wear that runs across sheet borders
def features():
    r = np.random.default_rng(1941)
    F = {}
    n = int((960 - FIRST) / SLAB)
    F["tone"], F["warm"] = r.normal(0, 1, (3, n + 8)), np.repeat(r.normal(0, 1, (3, n // 4 + 3)), 4, 1)
    cracks, seals = [], []
    for j in range(n):
        s = FIRST + j * SLAB
        for L in range(3):
            a, b = centre(s) - 1.5 * LANE + L * LANE, centre(s) - .5 * LANE + L * LANE
            u = r.random()
            old = s > 880 or s < 40 or 262 < s < 300 or 484 < s < 520
            if u < (.19 if old else .095):               # crack right across the slab
                x = s + r.uniform(.25, .75) * SLAB
                p = bridge(r, (x, a), (x + r.normal(0, .5), b), .085)
                (seals if r.random() < .20 else cracks).append((p, r.uniform(.40, .85)))
                if r.random() < .4:
                    k = r.integers(len(p) // 4, 3 * len(p) // 4)
                    cracks.append((bridge(r, p[k], p[k] + [r.choice([-1, 1]) * r.uniform(.6, 2.4), r.uniform(-1.4, 1.4)], .10), r.uniform(.25, .55)))
            elif u < (.30 if old else .165):             # corner break
                q, w = r.uniform(.35, 1.5, 2)
                cs, ct = (s if r.random() < .5 else s + SLAB), (a if r.random() < .5 else b)
                ds, dt = (1 if cs == s else -1), (1 if ct == a else -1)
                cracks.append((bridge(r, (cs + ds * q, ct), (cs, ct + dt * w), .06, .05), r.uniform(.45, .9)))
            elif u < (.37 if old else .20):              # crack along the lane
                y = a + r.uniform(.25, .75) * LANE
                q = r.uniform(.4, 1.0) * SLAB
                cracks.append((bridge(r, (s, y), (s + q, y + r.normal(0, .4)), .10), r.uniform(.3, .7)))
    F["cracks"], F["seals"] = cracks, seals
    ch = []                                              # chipped joints, mostly at slab corners
    for _ in range(560):
        s = FIRST + r.integers(0, n) * SLAB
        L = r.integers(0, 4)
        t = centre(s) - 1.5 * LANE + L * LANE
        if r.random() < .55:
            t += r.uniform(0, LANE) * (1 if L < 3 else -1)
        else:
            s += r.uniform(0, SLAB) * (r.random() < .5)
        ch.append((s + r.normal(0, .02), t + r.normal(0, .02), float(np.clip(r.lognormal(-3.05, .62), .018, .24)), r.random()))
    F["chips"] = ch
    F["mend"] = [(FIRST + r.integers(2, n - 2) * SLAB + r.choice([-1, 1]) * r.uniform(.1, .5), None, r.integers(0, 4), r.uniform(.3, 1.3), r.uniform(.25, .8), r.random()) for _ in range(22)]
    # landings leave pairs of main-wheel marks; most traffic lands on 22
    st = []
    for k in range(1050):
        side22 = r.random() < .76
        s0 = r.normal(812, 52) if side22 else r.normal(118, 46)
        d = -1 if side22 else 1
        c = r.normal(0, .62)
        g = r.choice([.95, 1.2, 1.35, 1.6], p=[.2, .35, .3, .15]) * r.uniform(.94, 1.06)
        w, a = r.uniform(.10, .19), r.beta(1.6, 5) * (.36 if side22 else .28)
        for q in (-1, 1):
            if r.random() < .10:
                continue
            L = r.gamma(2.2, 6.5) + 3
            st.append((s0 + r.normal(0, 1.2), s0 + d * L, c + q * g, r.normal(0, .004), w, a * r.uniform(.6, 1.2)))
        if r.random() < .25:                             # nose wheel, further on
            st.append((s0 + d * r.uniform(8, 30), s0 + d * r.uniform(35, 80), c, r.normal(0, .003), w * .8, a * .35))
    for k in range(9):                                   # a few hard landings and locked wheels
        s0, d = (r.normal(800, 60), -1) if r.random() < .7 else (r.normal(140, 50), 1)
        g, c = r.choice([1.2, 1.35]), r.normal(0, .8)
        for q in (-1, 1):
            st.append((s0, s0 + d * r.uniform(9, 26), c + q * g, r.normal(0, .006), .15, r.uniform(.30, .55)))
    for k in range(520):                                 # faint tracks all along
        s0 = r.uniform(-20, 905)
        st.append((s0, s0 + r.uniform(20, 110), r.choice([-1, 1]) * r.normal(1.4, .55), r.normal(0, .002), r.uniform(.10, .2), r.uniform(.01, .045)))
    F["streaks"] = st
    tr = []                                              # turning tracks at the exits and both ends
    for sx, tx, dirs in ((283.4, 36, (-1, 1)), (503.9, 36, (-1, 1)), (-26, 36, (1,)), (934, 36, (-1,))):
        for k in range(26):
            d, R, off = r.choice(dirs), r.uniform(11, 21), r.normal(0, 1.5)
            q = np.linspace(0, math.pi / 2, 40)
            j = r.normal(0, .5)
            for g in (-1.25, 1.25):
                x = sx + off + d * (R + g) * (1 - np.sin(q))
                y = centre(sx) + j + (R + g) * (1 - np.cos(q))
                p = np.column_stack([np.r_[x[0] + d * r.uniform(8, 30), x, x[-1]], np.r_[y[0], y, max(tx, y[-1] + .1)]])
                tr.append((p, r.uniform(.03, .16)))
    lead = [np.array(q, float) for q in ([(296, 37), (300, 48), (309, 72), (321, 104), (336, 128), (362, 141)], [(276, 37), (289, 48), (303, 76), (318, 106), (333, 131), (352, 150)],
                                         [(500, 37), (489, 52), (482, 76), (470, 104), (456, 126), (430, 138)], [(520, 37), (503, 46), (487, 72), (474, 104), (461, 132), (440, 150)])]
    for q in lead:                                       # faint tracks from the taxiway to the apron
        for k in range(9):
            o = np.array([r.normal(0, 1.2), r.normal(0, .8)])
            t = np.linspace(0, 1, 60)
            L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
            P = np.column_stack([np.interp(t * L[-1], L, q[:, i]) for i in (0, 1)]) + o
            P = np.column_stack([cv2.GaussianBlur(P[None, :, i], (0, 0), 5, borderType=cv2.BORDER_REPLICATE)[0] for i in (0, 1)])
            u = np.gradient(P, axis=0)
            u /= np.linalg.norm(u, axis=1)[:, None]
            for g in (-1.25, 1.25):
                tr.append((P + np.column_stack([-u[:, 1], u[:, 0]]) * g, r.uniform(.03, .10)))
    F["turns"] = tr
    sp = []                                              # drips and rust specks on the runway
    for k in range(420):
        s = r.uniform(-30, 925)
        sp.append((s, centre(s) + r.normal(0, 1.5), float(r.lognormal(-3.3, .7)), r.uniform(.15, .55), 0))
    for k in range(34):
        s = r.choice([r.normal(-24, 8), r.normal(282, 9), r.normal(503, 9), r.normal(925, 9), r.uniform(0, 900)])
        sp.append((s, centre(s) + r.normal(0, 3.2), r.uniform(.12, .5), r.uniform(.14, .38), 0))
    for k in range(110):
        s = r.uniform(-30, 925)
        sp.append((s, centre(s) + r.uniform(-9, 9), r.uniform(.015, .06), r.uniform(.3, .7), 1))
    F["spots"] = sp
    # old asphalt beside the concrete
    ac = []
    for q in (-1, 1):
        for s in np.cumsum(r.gamma(4, 2.6, 100)) - 38:
            ac.append((bridge(r, (s, centre(s) + q * 9.35), (s + r.normal(0, 1.0), q * r.uniform(12.5, 16.5)), .13), r.uniform(.4, .9)))
        for k in range(110):
            s, y = r.uniform(-38, 950), q * r.uniform(10, 16)
            ac.append((bridge(r, (s, y), (s + r.gamma(3, 3.2), y + r.normal(0, .5)), .12), r.uniform(.3, .85)))
    F["edgecracks"] = ac
    # paving seams and thermal cracks of the taxiway, apron and parking
    sm = []
    for t in np.arange(124.5, 181, 3.55):
        for s in np.arange(318, 470, 24.0):
            if r.random() < .6:
                sm.append((bridge(r, (s, t + r.normal(0, .03)), (s + 24, t + r.normal(0, .03)), .018, .25), r.uniform(.35, .85)))
    for t, lo, hi in ((37.0, -34, 938), (34.1, -34, 938), (39.9, -34, 938)):
        for s in np.arange(lo, hi, 21.0):
            if r.random() < (.8 if t == 37.0 else .5):
                sm.append((bridge(r, (s, t + r.normal(0, .03)), (min(s + 21, hi), t + r.normal(0, .03)), .02, .25), r.uniform(.3, .8)))
    for s in np.cumsum(r.gamma(5, 2.7, 80)) - 34:        # across the taxiway
        if s < 936:
            sm.append((bridge(r, (s, 32.7), (s + r.normal(0, .8), 41.2), .11), r.uniform(.35, .85)))
    for s in np.cumsum(r.gamma(5, 2.5, 16)) + 318:       # across the apron
        t0 = 123
        while t0 < 180:
            t1 = t0 + r.uniform(9, 26)
            if r.random() < .75:
                sm.append((bridge(r, (s + r.normal(0, .2), t0), (s + r.normal(0, 1.4), min(t1, 181)), .13), r.uniform(.35, .85)))
            t0 = t1
    for k in range(170):                                 # parking area: no pattern left
        s, t, a = r.uniform(300, 402), r.uniform(182, 340), r.uniform(0, math.pi)
        q = r.gamma(3, 3.4)
        sm.append((bridge(r, (s, t), (s + math.cos(a) * q, t + math.sin(a) * q), .20), r.uniform(.35, .9)))
    F["seams"] = sm
    F["aseals"] = [(bridge(r, (40.8, 32.6), (40.9, 41.3), .01), .95), (bridge(r, (865.7, 32.6), (865.8, 41.3), .01), .95)] + \
                  [(bridge(r, (s, t), (s + r.uniform(4, 16), t + r.normal(0, .6)), .10), r.uniform(.5, .9)) for s, t in zip(r.uniform(322, 440, 14), r.uniform(126, 178, 14))] + \
                  [(bridge(r, (s, 32.7), (s + r.normal(0, .5), 41.2), .08), r.uniform(.5, .9)) for s in r.uniform(-20, 920, 13)]
    pa = [(r.uniform(-30, 940), r.choice([-1, 1]) * r.uniform(10.2, 15), r.uniform(.6, 4.5), r.uniform(.5, 2.2), r.normal(0, .06), r.random()) for _ in range(60)]
    pa += [(r.uniform(-20, 930), r.uniform(33.5, 40.5), r.uniform(1, 7), r.uniform(.8, 3.2), r.normal(0, .02), r.random()) for _ in range(30)]
    pa += [(r.uniform(325, 452), r.uniform(126, 178), r.uniform(1.2, 6), r.uniform(1, 3.4), r.normal(0, .03), r.random()) for _ in range(20)]
    pa += [(r.uniform(318, 402), r.uniform(182, 300), r.uniform(.8, 5), r.uniform(.7, 3), r.uniform(-.6, .6), r.random()) for _ in range(26)]
    F["patch"] = pa
    oil = []
    for s, t in ((352, 134), (366, 134), (381, 133), (395, 134), (405, 133), (420, 134), (438, 139), (350, 168), (364, 169), (380, 169), (394, 170), (407, 171), (421, 170), (434, 169)):
        for k in range(r.integers(2, 6)):                # where aircraft stand
            oil.append((s + r.normal(0, .6), t + r.normal(0, .8), float(np.clip(r.lognormal(-1.7, .6), .05, .7)), r.uniform(.2, .6)))
    for k in range(90):
        oil.append((r.uniform(-30, 935), r.normal(37, 1.0), float(np.clip(r.lognormal(-3, .7), .02, .3)), r.uniform(.15, .5)))
    for k in range(70):
        oil.append((r.uniform(322, 384), r.uniform(184, 300), float(np.clip(r.lognormal(-2, .7), .04, .6)), r.uniform(.12, .45)))
    F["oil"] = oil
    return F


def pads():
    """Concrete areas beyond the plain strip: new ones, and the old turn pad."""
    return site.SLABS, site.TURNPAD


def rubber(c, F):
    A = np.zeros((c.H, c.W), np.float32)
    x = c.x[0]
    for s0, s1, t, sl, w, a in F["streaks"]:
        lo, hi = min(s0, s1), max(s0, s1)
        i0, i1 = max(0, int((lo - c.x0) / c.px)), min(c.W, int((hi - c.x0) / c.px))
        if i1 - i0 < 8:
            continue
        q = np.abs(x[i0:i1] - s0) / abs(s1 - s0)         # 0 at touchdown
        along = smooth(q, 0, .06) * (1 - smooth(q, .35, 1.0)) * a
        mid = (centre(x[i0:i1]) + t + sl * (x[i0:i1] - s0) - c.y0) / c.px
        k = int(w / c.px) + 3
        j0, j1 = max(0, int(mid.min()) - k), min(c.H, int(mid.max()) + k)
        if j0 >= j1:
            continue
        d = np.abs(np.arange(j0, j1, dtype=np.float32)[:, None] + .5 - mid[None, :]) * c.px
        p = (1 - smooth(d, w * .34, w * .60)) * (.72 + .28 * smooth(d, 0, w * .42))      # darker shoulders of the tire
        A[j0:j1, i0:i1] = 1 - (1 - A[j0:j1, i0:i1]) * (1 - p * along[None, :])
    return A


def tracks(c, F):
    T = np.zeros((c.H, c.W), np.float32)
    for p, a in F["turns"]:
        q = c.pix(p)
        if q[:, 0].max() < 0 or q[:, 0].min() > c.W * 16 or q[:, 1].max() < 0 or q[:, 1].min() > c.H * 16:
            continue
        m = np.zeros((c.H, c.W), np.uint8)
        cv2.polylines(m, [q], False, 255, max(1, round(.14 / c.px)), cv2.LINE_AA, 4)
        T = 1 - (1 - T) * (1 - m.astype(np.float32) / 255 * a)
    return T


def paint_on(c, m, col, left, keep, h=.0012):
    """Paint with worn spots: m = shape, left = how much has survived."""
    p = m * left
    shade = 1 + .02 * c.noise(.5, 4, 53) + .025 * c.noise(.05, 2, 55)
    c.rgb += (np.array(col, np.float32) / 255 * shade[..., None] - c.rgb) * (p * keep)[..., None]
    c.h += h * p
    c.gloss += .09 * p
    return p


# ---------------------------------------------------------------- sheets
def canvas(name):
    a, b, w, h, px = SHEETS[name]
    return Canvas(w, h, a * px, b * px, px, a, b, seed=4)


def fades(c):
    """Soft outer edge of the runway and taxiway sheets."""
    s, y = c.x, c.y
    j = .8 * c.noise(1.8, 4, 47) + .22 * c.noise(.2, 3, 48)
    f = smooth(y + j, -18.2, -16.3) * (1 - smooth(y + .4 * j, 42.4, 43.6))
    return f * smooth(s + j, -39.4, -37.0) * (1 - smooth(s + 1.3 * j, 954.8, 957.6))


def paving(c, L, F, name):
    s, y = c.x, c.y
    old_edge = lambda k, d: .88 + .10 * smooth(np.abs(k.y), 11.0, 16.0)      # soil has all but buried what is left of the old runway
    strip = box(-38.5, -site.SHOULDER, 956, site.SHOULDER)
    if name[0] in "rt" and c.y0 < 16:
        asphalt(c, L, [strip], F, (124, 121, 113), old_edge, L.g, weak=.1, rough=.35, seams="edgecracks", wide=.9, rim=.3, mottle=(.10, .04), patch=.3, gain=OLD)
    if name in CORE:
        # the parking area: gray near the terminal and the road, sand toward its outer edges
        near = unary_union([LineString([(384, 200), (404, 214), (398, 230), (388, 239)]).buffer(1), site._road])
        def lot(k, d):
            m = 1 - k.area(near.buffer(2.2))
            q = cv2.resize(np.minimum(cv2.distanceTransform((cv2.resize(m, (k.W // 8, k.H // 8), interpolation=cv2.INTER_AREA) > .5).astype(np.uint8), cv2.DIST_L2, 5), 1e3) * 8 * k.px, (k.W, k.H), interpolation=cv2.INTER_LINEAR)
            west = smooth(334 + (k.y - 170) * -.03 - k.x, -6, 14)
            return .10 + .34 * smooth(q, 1, 26) + .45 * west + .25 * smooth(k.y, 285, 300) * smooth(q, 3, 9)
        # gravel and broken-up paving, then the paved drive with its net of cracks
        asphalt(c, L, [site.LOT.difference(site.OVAL)], F, (121, 119, 112), lot, L.g, weak=.12, rough=.35, wide=.5, coarse=.7, rim=.4, mottle=(.17, .05), patch=.4, streak=0, gain=GRAVEL)
        asphalt(c, L, [site.DRIVEWAY], F, (87, 86, 82), lambda k, d: .03 + .14 * np.exp(-np.maximum(d, 0) / .4), None, weak=.40, rough=.07, wide=.05, coarse=.2, rim=.4, reach=.09, clean=True, mottle=(.09, .05), patch=.7, streak=0, gain=1)
        asphalt(c, L, [site.DRIVE], F, (138, 136, 127), lambda k, d: .22, L.p, weak=.3, rough=.07, wide=.05, rim=.3, reach=.09, clean=True)
    film = lambda k, d: np.full((k.H, k.W), -.06, np.float32)
    asphalt(c, L, [site.APRON, *site.CONNECT], F, L.p, film, L.p, weak=.16, rough=.06, wide=.045, coarse=.12, rim=.42, reach=.07, clean=True)
    joint = cr = m = np.zeros((c.H, c.W), np.float32)
    if name[0] == "r" or name in ("twy_00", "twy_11"):
        tp = (y - centre(s)).astype(np.float32)
        at = np.abs(tp)
        new, old = pads()
        lip = c.noise(.35, 3, 42) * .010
        m_new = np.maximum((1 - smooth(at + lip, HALF - .012, HALF + .012)) * smooth(s, FIRST - .02, FIRST + .02) * (1 - smooth(s, 928.98, 929.02)), c.area(new))
        m_old = c.area(old) * (1 - c.area(new))
        m = np.clip(np.maximum(m_new, m_old), 0, 1).astype(np.float32)
        gap = np.exp(-np.maximum(at - HALF, 0) / .10) * (at > HALF - .02) * (1 - m) * (np.abs(s - 446) < 483)
        c.mix((78, 70, 57), np.clip(gap * (.45 + .25 * c.noise(.25, 3, 43)), 0, .8))
        joint, cr = concrete(c, L, F, m, m_old)
        # sealed joint where the slabs meet the asphalt
        seal = c.area([LineString(q).buffer(.013) for q in (((273.1, 14.3), (294.3, 14.3)), ((493.1, 14.1), (514.6, 14.1)), ((928.8, 13.4), (939.6, 13.4)), ((-35.6, 30), (-17, 30)))])
        c.mix((48, 46, 43), seal * np.clip(.62 + .2 * c.noise(.5, 3, 44), 0, .9))
    # paint
    chip = c.noise(.10, 3, 51) + .55 * c.noise(.9, 4, 52)
    left = lambda wear: (1 - smooth(chip + wear + .9 * joint + .9 * cr, 1.25, 1.8)) * .95
    if name[0] == "r":
        track = np.exp(-((at - 1.45) / .75) ** 2)
        white, yellow, black = markings()
        mw = c.area(white)
        pb = paint_on(c, c.area(black) * (1 - mw), BLACK, left(.15 + .35 * track), .80)
        pw = paint_on(c, mw, WHITE, left(.02 + .45 * track), .93)
        py = paint_on(c, c.area(yellow), YELLOW, left(.25), .88)
        c.mix((156, 147, 129), np.maximum(np.maximum(pw, py), pb) * smooth(c.noise(.7, 5, 54), .5, 2.2) * .28)
    ty, tb = taxi_markings()
    b = c.area(tb)
    if name[0] in "rt" or name == "west" or name == "east":
        paint_on(c, b, BLACK, left(.45), .62)
        paint_on(c, c.area(ty), OLDYELLOW, left(.55 + .35 * c.noise(2.5, 4, 60)), .66)
    if name == "apron":                                  # what is left of an old white line and a loading zone
        paint_on(c, c.area([LineString([(332, 160.2), (345, 161.4), (360, 162.3)]).buffer(.10, cap_style=2)]), WHITE, left(.95), .7)
        z = Polygon([(394.6, 214.4), (400.2, 217.6), (397.6, 222.4), (391.8, 219.4)])
        paint_on(c, c.area([z]), (98, 126, 140), left(.85), .48)
        paint_on(c, c.area([z.exterior.buffer(.06)]), WHITE, left(.9), .65)
    # rubber sits on the brush marks and skips the grooves
    T = tracks(c, F)
    A = np.zeros_like(T)
    if name[0] == "r":
        A = rubber(c, F) * np.clip(.93 + .05 * c.noise(.5, 3, 56, sx=.06) + .08 * c.noise(.8, 4, 57), .5, 1.1) * (1 - .5 * joint)
        A = np.clip(A, 0, .80)
        wide = .045 * np.exp(-((at - 1.5) / 1.0) ** 2) * (np.exp(-((s - 790) / 95) ** 2) + .5 * np.exp(-((s - 125) / 80) ** 2))
        c.mix((44, 43, 42), 1 - (1 - A) * (1 - T * .8 * m) * (1 - wide))
        c.gloss += .08 * A
        for x, t, r, a, kind in F["spots"]:
            w = c.blob(x, t, r)
            if w:
                w, d = w
                q = (1 - smooth(d + .22 * chip[w], .35, 1.05)) * a
                c.rgb[w] += (np.array((62, 54, 46) if kind == 0 else (142, 88, 50), np.float32) / 255 - c.rgb[w]) * q[..., None]
                if kind == 0:
                    c.gloss[w] += q * .22
    else:
        c.mix((52, 51, 49), T * .55)
    if m.any():                                          # sand creeps in from the edges and collects at the ends and exits
        drift = c.noise(5.5, 5, 58, sx=1.8) * .8 + c.noise(.9, 5, 59, sx=2.6) * .45
        ends = np.exp(-np.maximum(s + 38, 0) / 13) * .8 + np.exp(-np.maximum(958 - s, 0) / 20) * 1.05
        exits = (np.exp(-((s - 283.7) / 15) ** 2) + np.exp(-((s - 503.9) / 15) ** 2)) * smooth(tp, 3, 14)
        amt = smooth(at, 6.0, 9.7) * .92 + ends + .22 * exits - 1.36 + drift * .40
        du = smooth(amt, -.2, 1.25) * m * (1 - .35 * A)
        soil = L.map(c, L.g) * 1.05 * L.grain(c, "Ground079S", 1) ** .8
        c.mix(soil, du * .72)
        c.gloss -= .10 * du
        c.dirt += .35 * du
        c.h += .0012 * du
    c.gloss[:] = np.clip(c.gloss, .03, .7)


def sheet(name, L, F):
    c = canvas(name)
    if name == "ground":
        fine_dirt(c, L)
        ground(c)
        return c
    dirt(c, L)
    paving(c, L, F, name)
    if name in CORE:
        s0, _, s1, _ = inner(name).bounds
        # no fade beside the taxiway: the taxiway sheets fade there, and grass would show through both
        d = distance(c, FINE.union(box(max(s0, 238), 0, min(s1, 553), 42)) if c.y0 < 42 else FINE)
        j = .5 * c.noise(1.8, 4, 47) + .15 * c.noise(.2, 3, 48)
        c.a = (smooth(d + j, .5, 2.6) * smooth(c.y + .25 * j, 41.05, 41.95)).astype(np.float32)
        if name == "apron":                              # its western edge lies in the middle of the sand
            c.a *= smooth(c.x + 1.5 * j, 317, 322)
    else:
        c.a = fades(c).astype(np.float32)
    return c


def fine_dirt(c, L, f=4, n=1024):
    """Paint the soil at four times the resolution, tile by tile, and average it down, so it matches the detailed sheets."""
    for j in range(0, c.H, n):
        for i in range(0, c.W, n):
            if not box(c.x0 + i * c.px, c.y0 + j * c.px, c.x0 + (i + n) * c.px, c.y0 + (j + n) * c.px).intersects(site.PLATEAU.buffer(12)):
                k = Canvas(n, n, c.x0 + i * c.px, c.y0 + j * c.px, c.px, c.gx + i, c.gy + j, c.seed)
            else:
                k = Canvas(n * f, n * f, c.x0 + i * c.px, c.y0 + j * c.px, c.px / f, (c.gx + i) * f, (c.gy + j) * f, c.seed)
            dirt(k, L)
            for a in ("rgb", "h", "gloss", "refl", "water", "dirt"):
                v = np.broadcast_to(getattr(k, a), k.rgb.shape if a == "rgb" else (k.H, k.W)).astype(np.float32)
                getattr(c, a)[j:j + n, i:i + n] = v if k.W == n else cv2.resize(v, (n, n), interpolation=cv2.INTER_AREA)


def ground(c):
    """Whole levelled area at 26 cm per pixel, under everything else."""
    d = distance(c, site.PLATEAU)
    c.a = smooth(d + 4.5 * c.noise(22, 5, 93) * .5 + 1.2 * c.noise(4, 4, 94), 0, 11).astype(np.float32)
    c.h *= .4


def patio(tmp, out, texconv, cc0):
    """Seamless red clay paving, ten by ten tiles of 30.5 cm."""
    n, N = 1024, 10
    c = Canvas(n, n, 0, 0, .305 * N / n, seed=9)
    r = np.random.default_rng(12)
    wrap = lambda cell, seed: sum(cv2.resize(np.pad(np.random.default_rng(seed * 9 + o).random((cell * 2 ** o,) * 2), 2, mode="wrap").astype(np.float32), None, fx=(q := n // (cell * 2 ** o)), fy=q, interpolation=cv2.INTER_CUBIC)[2 * q:2 * q + n, 2 * q:2 * q + n] * .55 ** o for o in range(5)) - 1.05
    u, v = np.meshgrid((np.arange(n) + .5) / n * N, (np.arange(n) + .5) / n * N)
    i, j = u.astype(int), v.astype(int)
    k = r.random((N, N))[j, i][..., None]
    c.rgb[:] = np.array((143, 82, 64), np.float32) / 255 * (1 - k) + np.array((172, 107, 84), np.float32) / 255 * k
    a, b = wrap(8, 1), wrap(32, 2)
    c.mul((1 + .16 * a + .14 * b).astype(np.float32))
    c.mix((170, 146, 120), np.clip(wrap(8, 3) * 1.4, 0, .45))
    e = np.minimum(.5 - np.abs(u - i - .5), .5 - np.abs(v - j - .5)) * .305
    g = 1 - smooth(e + .0012 * b, .0040, .0075)
    c.mix((166, 150, 128), g * .85)
    c.h[:] = -.004 * g + r.normal(0, .0009, (N, N))[j, i] * smooth(e, .004, .02) + .0008 * b
    c.gloss[:] = .34 - .16 * g + .04 * a
    c.water[:] = np.clip(.2 + .6 * g + .2 * a, 0, 1)
    c.dirt[:] = np.clip(.03 + .2 * g, 0, 1)
    c.save("patio", tmp, out, texconv, nscale=1, wscale=2, alpha=False)


def floor(tmp, out, texconv, cc0):
    """Seamless worn concrete floor, 6.1 m square, with sawn joints every 3.05 m: the ground inside the hangar."""
    n = 1024
    c = Canvas(n, n, 0, 0, 6.1 / n, seed=11)
    wrap = lambda cell, seed: sum(cv2.resize(np.pad(np.random.default_rng(seed * 9 + o).random((cell * 2 ** o,) * 2), 2, mode="wrap").astype(np.float32), None, fx=(q := n // (cell * 2 ** o)), fy=q, interpolation=cv2.INTER_CUBIC)[2 * q:2 * q + n, 2 * q:2 * q + n] * .5 ** o for o in range(3)) - .875
    a, b, d = wrap(4, 1), wrap(16, 2), wrap(64, 3)
    c.rgb[:] = np.array((104, 101, 95), np.float32) / 255
    c.mul((1 + .16 * a + .10 * b + .06 * d).astype(np.float32))
    c.mix((58, 54, 48), np.clip(wrap(8, 4) * 1.5 - .25, 0, .5))
    u, v = np.meshgrid((np.arange(n) + .5) / n * 6.1, (np.arange(n) + .5) / n * 6.1)
    e = np.minimum(np.abs((u + 1.525) % 3.05 - 1.525), np.abs((v + 1.525) % 3.05 - 1.525))
    g = 1 - smooth(e, .003, .009)
    c.mix((52, 49, 44), g * .8)
    c.h[:] = -.003 * g + .0006 * d
    c.gloss[:] = .30 - .1 * g + .04 * a
    c.water[:], c.dirt[:] = .1, .03
    c.save("floor", tmp, out, texconv, nscale=1, wscale=2, alpha=False)


def soil_detail(out, cc0, n=1024):
    """Seamless fine structure of the soil: X-Plane lays it over the coarse ground sheet every 5 m. Mid-gray leaves the ground as it is."""
    a = 0
    for name, part in (("Ground103", .6), ("Ground079S", .5)):
        f = [q for q in glob.glob(str(Path(cc0) / name / "*Color*")) if q.lower().endswith((".jpg", ".png"))][0]
        g = cv2.resize(cv2.imread(f), (n, n), interpolation=cv2.INTER_AREA).mean(2).astype(np.float32)
        a = a + part * (g / cv2.GaussianBlur(np.pad(g, n // 2, mode="wrap"), (0, 0), 70)[n // 2:-(n // 2), n // 2:-(n // 2)] - 1)
    a = 127.5 + np.clip(a / a.std() * 17, -52, 52)
    cv2.imwrite(str(Path(out) / "soil_detail.png"), np.dstack([np.full((n, n, 3), 128, np.uint8), a.astype(np.uint8)]))


def pol(out, name, group, surface, decal, w, h, wrap=False):
    t = ["A", "850", "DRAPED_POLYGON", "", f"LAYER_GROUP {group}", f"{'TEXTURE' if wrap else 'TEXTURE_NOWRAP'} {name}.dds", f"TEXTURE_NORMAL 1.0 {name}_NML.png", f"WEATHER {name}_wm.png",
         "NORMAL_METALNESS", f"SCALE {w:g} {h:g}", f"SURFACE {surface}"]
    if decal:                                            # own detail: every 5 m, its alpha channel at a steady strength whatever the color of the ground
        t.append(f"DECAL_LIB {decal}" if decal.startswith("lib/") else f"DECAL_PARAMS_PROJ 5 5 0 0 0 0 0 0 0 0 0 0 0 0 .6 {decal}")
    (Path(out) / f"{name}.pol").write_text("\n".join(t) + "\n", newline="\n")


# X-Plane's asphalt and stony soil details grow stronger on bright ground and bury the edges in gravel; this one is even
FINEST = "lib/g10/decals/apt_concrete_1t.dcl"
LAYERS = {"ground": ("shoulders -2", "dirt", "soil_detail.png"), "west": ("taxiways 1", "asphalt", FINEST), "east": ("taxiways 2", "asphalt", FINEST),
          "hangar": ("taxiways 3", "asphalt", FINEST), "apron": ("taxiways 4", "asphalt", FINEST), "patio": ("taxiways 5", "concrete", None), "floor": ("taxiways 5", "concrete", None)}
TILES = {"patio": (patio, 3.05), "floor": (floor, 6.1)}  # small pictures that repeat


def main(npz, cc0, tmp, out, texconv, *names):
    if not names:                                        # everything: four painters side by side
        g = [[], [], [], []]
        for i, n in enumerate(["apron", "east", "west", "hangar", "ground", *(n for n in SHEETS if n[:3] == "rwy"), *(n for n in SHEETS if n[:3] == "twy"), *TILES]):
            g[i % 4].append(n)
        jobs = [subprocess.Popen([sys.executable, "-B", __file__, npz, cc0, tmp, out, texconv, *n]) for n in g]
        sys.exit(max(j.wait() for j in jobs))
    out = Path(out) / "ground"
    out.mkdir(parents=True, exist_ok=True)
    Path(tmp).mkdir(parents=True, exist_ok=True)
    L, F = Look(npz, cc0), features()
    for n in names or [*SHEETS, *TILES]:
        t = time.time()
        if n in TILES:
            draw, size = TILES[n]
            draw(tmp, out, texconv, cc0)
            pol(out, n, *LAYERS[n], size, size, wrap=True)
        else:
            c = sheet(n, L, F)
            c.save(n, tmp, out, texconv)
            s0, t0, s1, t1 = bounds(n)
            pol(out, n, *(LAYERS.get(n) or (("runways 0", "concrete", FINEST) if n[0] == "r" else ("taxiways 0", "asphalt", FINEST))), s1 - s0, t1 - t0)
            if n == "ground":
                soil_detail(out, cc0)
        print(n, "%.0fs" % (time.time() - t), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])

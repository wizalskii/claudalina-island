"""The white sliding-door hangar, as photographed with its fourth door open.

Built in its own axes: x runs towards the east side, y towards the apron (north).
"""
import json
import math
from pathlib import Path

import numpy as np

from kit import ALL, FAR, MID, NEAR, Z, Frame, Kit, unit
from parts import *

M = json.loads((Path(__file__).parents[2] / "data" / "measurements.json").read_text())
EAST, WEST = lambda x: 11.48 - .331 * x, lambda x: 11.79 + .332 * x   # roof tops from lidar
RX = (11.48 - 11.79) / (.332 + .331)
RZ = EAST(RX)
top = lambda x: min(EAST(x), WEST(x))
HEAD = 6.3                                              # door header
F = .10                                                 # floor
IN = (.34, .33, .31)                                    # interior is kept dark


def sash(n=4):
    """Steel sash: two rows of small-paned units."""
    def fill(k, f, s0, s1, a, b, d):
        w, h = (s1 - s0) / n, (b - a) / 2
        for i in range(n):
            for j in range(2):
                q = (s0 + i * w + .07, s0 + (i + 1) * w - .07, a + j * h + .06, a + (j + 1) * h - .06)
                c = [f.at(q[0], q[2], .012), f.at(q[1], q[2], .012), f.at(q[1], q[3], .012), f.at(q[0], q[3], .012)]
                W, H = q[1] - q[0], q[3] - q[2]
                # five by two panes; the thin bars are painted, because modelled ones break up into dots at a distance
                k.face(c, "glass_grid", uv=[(0, 0), (1.35, 0), (1.35, .72), (0, .72)], lod=ALL, dens=2.0)
                for x in (q[0], q[1]):
                    k.box(f.at(x, (q[2] + q[3]) / 2, .02), (.026, .022, H), f.rot(), "white_paint", trim="white", lod=NEAR, skip="YzZ")
                for z in (q[2], q[3]):
                    k.box(f.at((q[0] + q[1]) / 2, z, .022), (W, .022, .026), f.rot(), "white_paint", trim="white", lod=NEAR, skip="YxX")
    return fill


def panel_door(k, x0, x1, y, mat="door_sheet", windows=False, person=False):
    """One sliding door leaf from x0 (east) to x1 (west)."""
    f = Frame((x0, y), (x1, y))
    L = f.len
    q = [f.at(0, F - .04), f.at(L, F - .04), f.at(L, HEAD + .05), f.at(0, HEAD + .05)]
    k.face(q, mat, uv=[(0, 0), (L, 0), (L, HEAD), (0, HEAD)], dens=1.25)
    for s, sg in ((0, 1), (L, -1)):
        e = [f.at(s, F - .04, -.09), f.at(s, F - .04), f.at(s, HEAD + .05), f.at(s, HEAD + .05, -.09)]
        k.face(e if sg == 1 else e[::-1], "door_sheet", dens=.5)
    k.face([f.at(L, F - .04, -.09), f.at(0, F - .04, -.09), f.at(0, HEAD, -.09), f.at(L, HEAD, -.09)], "hangar_in", lod=NEAR, dens=.25, tint=IN)
    if windows:
        sash()(k, f, .12, L - .10, 2.13, 3.78, 0)
    if person:
        s = L - 1.85
        for a, b, w, h in ((s, .45, .03, 1.72), (s + .85, .45, .03, 1.72), (s + .425, 2.17, .88, .03), (s + .425, .45, .88, .03)):
            k.box(f.at(a, b + (h / 2 if w < .1 else 0), .012), (w, .02, h if w < .1 else .03), f.rot(), "white_paint", trim="white", lod=NEAR, skip="Y")
        k.tube([f.at(s + .1, 1.32, .05), f.at(s + .22, 1.32, .05)], .012, "metal", 6, NEAR, trim="metal")
    k.box(f.at(L / 2, F + .02, .03), (L, .06, .10), f.rot(), "metal", trim="metal", lod=NEAR, skip="Y")
    return f


def build():
    k = Kit(21)
    setup(k)
    ex, wx, fy = 15.05, -16.10, 16.10
    rex, rwx, my, by = 12.0, -12.85, 2.75, -15.65
    # ---- gable over the doors, with the painted lettering
    f = Frame((ex, fy), (wx, fy))
    pr = [(0, top(ex) - .07), (ex - RX, RZ - .07), (f.len, top(wx) - .07)]
    p = [f.at(0, HEAD), f.at(f.len, HEAD)] + [f.at(*q) for q in pr[::-1]]
    k.face(p, "gable", uv=[(0, 0), (f.len, 0)] + [(s, z - HEAD) for s, z in pr[::-1]], dens=1.5)
    k.face([f.at(0, HEAD, -.45), f.at(f.len, HEAD, -.45), f.at(f.len, HEAD), f.at(0, HEAD)], "door_sheet", dens=.5)
    k.box(f.at(f.len / 2, HEAD + .04, .015), (f.len, .05, .10), f.rot(), "white_paint", skip="Y", dens=.7)
    k.face([f.at(f.len, HEAD, -.4), f.at(0, HEAD, -.4)] + [f.at(s, z, -.4) for s, z in pr], "hangar_in", lod=NEAR, dens=.25, tint=IN)
    # vent and lamps
    c = f.at(15.09, 10.95)
    k.box(c + f.n * .02, (.74, .06, .74), f.rot(), "white_paint", trim="white", skip="Y", lod=NEAR | MID)
    k.face([f.at(14.78, 10.64, .055), f.at(15.40, 10.64, .055), f.at(15.40, 11.26, .055), f.at(14.78, 11.26, .055)], "dark", dens=.8)
    for i in range(7):
        z = 10.70 + i * .085
        a, b = f.at(14.78, z, .115), f.at(15.40, z, .115)
        k.face([a, b, b + Z * .05 - f.n * .055, a + Z * .05 - f.n * .055], "metal", trim="metal", lod=NEAR)
    k.tube([f.at(15.05, 11.44, 0), f.at(15.05, 11.44, .22), f.at(15.05, 11.34, .34)], .025, "metal_dark", 6, NEAR, trim="dark")
    k.tube([f.at(15.05, 11.40, .33), f.at(15.05, 11.24, .36)], [.05, .16], "white_paint", 10, NEAR, trim="white")
    for s, dx in ((1.05, .35), (30.1, -.35)):
        a = f.at(s, 6.62, .05)
        k.tube([a, a + f.n * .25], .02, "metal", 6, NEAR, trim="metal")
        k.tube([a + f.n * .25, a + f.n * .42 + f.u * dx * .3 - Z * .10], [.07, .11], "white_paint", 10, NEAR | MID, trim="white", caps=True)
    # ---- doors: three slid towards the east, one open bay, two on the west side
    panel_door(k, 15.05, 8.92, 15.56, windows=True)
    panel_door(k, 11.56, 5.32, 15.69)
    panel_door(k, 7.96, 1.80, 15.82, "door_mark")
    panel_door(k, -3.18, -9.68, 15.69)
    panel_door(k, -9.60, -16.10, 15.56, windows=True, person=True)
    for y in (15.56, 15.69, 15.82):
        k.box((-.5, y - .05, HEAD + .10), (31, .05, .12), None, "metal_dark", trim="dark", lod=NEAR)
        k.box((-.5, y - .05, F - .02), (31, .05, .05), None, "metal", trim="metal", lod=NEAR)
    for x in (ex + .02, wx - .02):                      # white corner posts beside the door tracks
        k.box((x - math.copysign(.09, x), fy - .27, HEAD / 2), (.20, .56, HEAD + .1), None, "white_paint", skip="zZ", dens=.7)
    # ---- side and back walls
    def side(p0, p1, z1, ops=(), dens=.8):
        w = k.wall(p0, p1, 0, z1, "ribbed", ops, dens=dens, reveal=.06)
        k.face([w.at(0, -3.2, .02), w.at(w.len, -3.2, .02), w.at(w.len, .25, .02), w.at(0, .25, .02)], "foundation", dens=.3)
        inn = [w.at(w.len, F, -.12), w.at(0, F, -.12)] + [w.at(s, z, -.12) for s, z in ([(0, z1), (w.len, z1)] if np.isscalar(z1) else z1)]
        k.face(inn, "hangar_in", lod=NEAR, dens=.22, tint=IN)
        return w
    win = lambda a, b: O(a, b, 2.1, 3.7, sash(max(1, int(round((b - a) / 1.45)))))
    ze, zw, zre, zrw = top(ex) - .08, top(wx) - .08, top(rex) - .08, top(rwx) - .08
    side((ex, my), (ex, fy), ze, [win(4.0, 9.8)])
    side((wx, fy), (wx, my), zw, [win(3.4, 9.2)])
    side((rex, my), (ex, my), [(0, top(rex) - .08), (ex - rex, ze)])
    side((wx, my), (rwx, my), [(0, zw), (rwx - wx, zrw)])
    side((rex, by), (rex, my), zre, [win(2.0, 4.9), win(7.7, 10.6), win(13.4, 16.3)])
    side((rwx, my), (rwx, by), zrw, [win(2.0, 4.9), win(7.7, 10.6), O(13.9, 14.85, F, 2.2, door("door", handle=True))])
    b = side((rwx, by), (rex, by), [(0, zrw), (RX - rwx, RZ - .08), (rex - rwx, zre)],
             [O(11.1, 12.9, 3.15, 5.65, window(4, 4, "glass_sky", "white_paint", fw=.05, mw=.028)), win(4.0, 6.9), win(17.4, 20.3)])
    # inside view of the back window
    q = [(-.85 + .9, 3.15), (-.85 - .9, 3.15), (-.85 - .9, 5.65), (-.85 + .9, 5.65)]
    k.face([(x, by + .14, z) for x, z in q], "glass_bright", uv=[(0, 0), (1.8, 0), (1.8, 2.5), (0, 2.5)], lod=NEAR | MID, dens=.9)
    for i in range(5):
        k.box((-1.75 + .45 * i, by + .16, 4.4), (.035, .03, 2.5), None, "dark", trim="dark", lod=NEAR, skip="yzZ")
        k.box((-.85, by + .165, 3.15 + .625 * i), (1.8, .03, .035), None, "dark", trim="dark", lod=NEAR, skip="yxX")
    # ---- roof
    ov = .28
    for x0, x1, y0, y1 in ((wx - ov, RX, my - .1, fy + .28), (RX, ex + ov, my - .1, fy + .28), (rwx - ov, RX, by - .25, my - .1), (RX, rex + ov, by - .25, my - .1)):
        fn = WEST if x1 == RX else EAST
        c = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        k.face([(x, y, fn(x)) for x, y in c], "roof_white", dens=.52)
        k.face([(x, y, fn(x) - .06) for x, y in c][::-1], "hangar_in", lod=NEAR | MID, dens=.16, tint=IN)
        for i in range(4):                              # thin exposed edges
            a, d = c[i], c[(i + 1) % 4]
            if a[0] == d[0] == RX or (abs(a[1] - (my - .1)) < .01 and abs(d[1] - (my - .1)) < .01 and y1 == my - .1):
                continue
            k.face([(*a, fn(a[0]) - .06), (*d, fn(d[0]) - .06), (*d, fn(d[0])), (*a, fn(a[0]))], "white_paint", trim="white", lod=NEAR | MID)
    k.beam((RX, by - .27, RZ + .02), (RX, fy + .30, RZ + .02), .36, .05, "white_paint", dens=.4)
    for fn, x in ((EAST, ex + ov), (WEST, wx - ov)):     # board along the rake
        k.beam((x, fy + .30, fn(x) - .07), (RX, fy + .30, RZ - .07), .035, .24, "white_paint", dens=.6)
    # ---- inside: floor, trusses, a workbench and drums
    fl = [(ex, my), (ex, fy - .2), (wx, fy - .2), (wx, my), (rwx, my), (rwx, by), (rex, by), (rex, my)]
    k.face([(x, y, F) for x, y in fl], "slab", lod=NEAR | MID, dens=.5, tint=(.55, .53, .50))
    k.face([(wx, fy - .2, F), (ex, fy - .2, F), (ex, fy - .2, -3.2), (wx, fy - .2, -3.2)][::-1], "foundation", dens=.3)
    k.face([(ex, fy - .2, F - .01), (ex, fy + .25, F - .06), (wx, fy + .25, F - .06), (wx, fy - .2, F - .01)], "slab", lod=NEAR | MID, dens=.6)
    k.face([(wx, fy + .25, -3.2), (ex, fy + .25, -3.2), (ex, fy + .25, F - .06), (wx, fy + .25, F - .06)][::-1], "foundation", dens=.3)
    for y in (12.6, 8.4, 4.2, -.3, -5.0, -9.8):
        x0, x1 = (wx + .15, ex - .15) if y > my else (rwx + .12, rex - .12)
        zb = min(top(x0), top(x1)) - .55
        t = dict(lod=NEAR, trim="dark")
        k.beam((x0, y, zb), (x1, y, zb), .10, .14, "metal_dark", **t)
        k.beam((x0, y, top(x0) - .22), (RX, y, RZ - .22), .10, .14, "metal_dark", **t)
        k.beam((x1, y, top(x1) - .22), (RX, y, RZ - .22), .10, .14, "metal_dark", **t)
        xs = np.linspace(x0, x1, 9)
        for i in range(8):
            a, b2 = xs[i], xs[i + 1]
            k.beam((a, y, zb), (a, y, max(zb + .05, top(a) - .25)), .06, .06, "metal_dark", **t)
            k.beam((a, y, zb), (b2, y, top(b2) - .25), .05, .05, "metal_dark", **t) if b2 <= RX + .1 else k.beam((b2, y, zb), (a, y, top(a) - .25), .05, .05, "metal_dark", **t)
        for x in (x0, x1):
            k.box((x, y, (F + zb) / 2), (.18, .18, zb - F), None, "metal_dark", trim="dark", lod=NEAR, skip="zZ")
    k.box((-.4, by + .12, 1.25), (rex - rwx - .4, .10, 2.3), None, "stucco", lod=NEAR, dens=.3, tint=(.55, .54, .52), skip="yz")
    for x in (-8.5, 5.6):
        k.box((x, by + .62, .98), (4.2, .8, .07), None, "wood", trim="wood", lod=NEAR)
        for d in (-1.95, 0, 1.95):
            k.box((x + d, by + .62, .52), (.09, .7, .86), None, "wood", trim="wood", lod=NEAR)
        for i in range(5):
            w, h = k.rng.uniform(.25, .6), k.rng.uniform(.2, .5)
            k.box((x - 1.7 + i * .8, by + .5, 1.02 + h / 2), (w, .35, h), None, ("bin", "sign_blue", "glaze_red")[i % 3], lod=NEAR, dens=.4, tint=(.5, .5, .5))
    for x, y, m in ((-10.6, -12.6, "sign_blue"), (-11.3, -12.2, "sign_blue"), (-10.9, -11.7, "bin"), (10.3, -13.4, "glaze_red"), (10.9, -12.8, "sign_blue")):
        k.tube([(x, y, F), (x, y, .98)], .29, m, 14, NEAR, dens=.5, caps=True, tint=(.55, .55, .55))
    # ---- outrigger that carries the open doors, with its braced stand
    k.box((18.25, 15.69, 6.22), (6.6, .34, .14), None, "white_paint", dens=.8)
    k.box((20.85, 15.69, -.9), (1.15, 1.25, 3.4), None, "concrete", dens=.6)
    for sy in (-.42, .42):
        k.beam((20.45, 15.69 + sy, .8), (20.68, 15.69 + sy * .4, 6.15), .11, .11, "white_paint", dens=.6)
        k.beam((21.22, 15.69 + sy, .8), (21.0, 15.69 + sy * .4, 6.15), .11, .11, "white_paint", dens=.6)
        for i in range(5):
            z = 1.5 + i * .95
            t = (z - .8) / 5.35
            a, b2 = (20.45 + .23 * t, 15.69 + sy * (1 - .6 * t), z), (21.22 - .22 * t, 15.69 + sy * (1 - .6 * t), z + (.5 if i % 2 else 0))
            k.beam(a, b2, .05, .05, "white_paint", trim="white", lod=NEAR)
    k.box((18.1, 15.69, 6.36), (.55, .3, .14), None, "metal", trim="metal", lod=NEAR)
    # west corner: low concrete wedge with a planter box
    a = [(-16.12, 15.0, -2.2), (-17.35, 15.0, -2.2), (-17.35, 16.05, -2.2), (-16.12, 16.05, -2.2)]
    t = [(-16.12, 15.0, .78), (-16.85, 15.0, .74), (-16.85, 16.05, .74), (-16.12, 16.05, .78)]
    m = [(-16.12, 15.0, .1), (-17.35, 15.0, .1), (-17.35, 16.05, .1), (-16.12, 16.05, .1)]
    for lo, hi, mt in ((a, m, "foundation"), (m, t, "concrete")):
        for i in (0, 1, 2):
            k.face([lo[i + 1], lo[i], hi[i], hi[i + 1]], mt, dens=.6)
    k.face([t[1], t[0], t[3], t[2]], "concrete", dens=.6)
    k.box((-16.45, 15.55, 1.02), (.5, .55, .5), None, "planter", dens=.8, skip="z")
    # ---- aerials along the ridge
    mast = lambda x, y, z1, r=.035: k.tube([(x, y, RZ - .3), (x, y, (RZ + z1) / 2), (x, y, z1)], [r, r * .7, .010], "metal", 6, NEAR | MID, trim="metal")
    for x, y, z1 in ((.25, -2.4, 15.1), (-1.2, -3.0, 16.6), (.25, -5.3, 16.0), (0, -8.6, 14.3), (.2, -10.7, 20.1), (.35, -13.5, 17.4), (.15, -14.6, 19.4)):
        mast(x, y, z1)
    k.tube([(RX + .1, -1.8, 13.1), (RX + .1, -15.2, 13.1)], .03, "metal", 6, NEAR | MID, trim="metal")
    for y in np.linspace(-1.8, -15.2, 7):
        k.tube([(RX + .1, y, RZ - .1), (RX + .1, y, 13.1)], .025, "metal", 5, NEAR, trim="metal")
    for y, z in ((-3.0, 14.2), (-3.0, 15.4)):           # small directional aerials
        k.tube([(-1.2, y, z), (.3, y, z)], .014, "metal", 5, NEAR, trim="metal")
        for i in range(6):
            k.tube([(-1.05 + i * .24, y - .22, z), (-1.05 + i * .24, y + .22, z)], .008, "metal", 4, NEAR, trim="metal")
    k.tube([(.2, -6.6, RZ), (.2, -6.6, 13.3)], .13, "white_paint", 10, NEAR | MID, dens=.5, caps=True)
    k.tube([(x, -14.2, WEST(x) + .72) for x in (-9.8, -5.2)], .028, "metal", 6, NEAR, trim="metal")
    for x in (-9.8, -7.5, -5.2):
        k.tube([(x, -14.2, WEST(x)), (x, -14.2, WEST(x) + .72)], .022, "metal", 5, NEAR, trim="metal")
    # ---- night lighting
    for s in (1.4, 29.7):
        k.lights.append((*f.at(s, 6.3, 1.1), 160, (1.0, .86, .66), "flood"))
    k.lights.append((*f.at(15.05, 11.0, 1.2), 110, (1.0, .84, .62), "flood"))
    k.lights.append((-.7, 4.0, 6.6, 420, (1.0, .83, .60), "bay"))
    k.lights.append((-.7, -8.0, 6.6, 420, (1.0, .83, .60), "bay"))
    flush_pots(k)
    out = Kit(22)
    a = math.radians(M["hangar_axis_deg"] - 90)
    R = np.array([[math.cos(a), math.sin(a), 0], [-math.sin(a), math.cos(a), 0], [0, 0, 1]])
    out.trims = {}
    out.merge(k, R, (*M["hangar_centre"], 0))
    return {"hangar": out}

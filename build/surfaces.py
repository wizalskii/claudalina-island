"""Weathered ground surfaces, painted on a Canvas in runway axes (x = s, y = t)."""
import glob
from pathlib import Path

import cv2
import numpy as np
from shapely import affinity
from shapely.geometry import box

import aerial as A
import site_plan as site
from paint import Canvas, cells, smooth


# X-Plane exposes far brighter than a photo viewer: with the colors of the aerial photo, concrete and white paint both turn white.
# These factors (on sRGB values) bring every surface to the reflectance of X-Plane's own worn pavement and of its terrain around the airport.
SOIL = .905
CONCRETE, ASPHALT, GRAVEL, OLD = np.array((.658, .664, .679), np.float32), .735, .75, .77


class Look:
    """Colours of the aerial photo and grain of the CC0 materials."""
    SIZE = {"Ground079S": 3.4, "Ground103": 4.6, "Asphalt031": 2.6, "Gravel043": 2.8, "Concrete048": 3.0, "Concrete034": 5.0}

    def __init__(self, npz, cc0):
        d = np.load(npz)
        self.g, self.p, self.lane = d["ground"].astype(np.float32) / 255 * SOIL, d["paving"].astype(np.float32) / 255, d["lane"]
        self.cc0, self.cache = Path(cc0), {}

    def map(self, c, img):
        k = max(1, int(.16 / c.px))
        w, h = c.W // k, c.H // k
        x = ((c.x0 + (np.arange(w) + .5) * c.px * k - A.S0) / A.PX - .5).astype(np.float32)
        y = ((c.y0 + (np.arange(h) + .5) * c.px * k - A.T0) / A.PX - .5).astype(np.float32)
        q = cv2.remap(img, np.tile(x, (h, 1)), np.tile(y[:, None], (1, w)), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        return np.clip(cv2.resize(q, (c.W, c.H), interpolation=cv2.INTER_CUBIC), .02, 1)

    def grain(self, c, name, seed, sharp=7.0):
        """Photo grain with its own shading divided out (mean 1); three shifted copies hide the repeat."""
        size = self.SIZE[name]
        key = (name, round(c.px, 6))
        if key not in self.cache:
            f = [q for q in glob.glob(str(self.cc0 / name / "*Color*")) if q.lower().endswith((".jpg", ".png"))][0]
            a = cv2.imread(f)[..., ::-1].astype(np.float32) / 255
            n = int(round(size / c.px))
            a = cv2.resize(a, (n, max(1, n * a.shape[0] // a.shape[1])), interpolation=cv2.INTER_AREA)
            q = max(3, n // 9)
            low = cv2.GaussianBlur(np.pad(a, ((3 * q, 3 * q), (3 * q, 3 * q), (0, 0)), "wrap"), (0, 0), q)[3 * q:-3 * q, 3 * q:-3 * q]
            a = np.clip(a / np.maximum(low, .02), .35, 2.4)
            self.cache[key] = a if name == "Ground079S" else a.mean(2, keepdims=True)      # only soil keeps colored grains
        d = self.cache[key]
        m, n = d.shape[:2]
        r = np.random.default_rng(seed * 101 + 7)
        out, ws = np.zeros((c.H, c.W, d.shape[2]), np.float32), np.zeros((c.H, c.W, 1), np.float32)
        for i in range(3):
            ox, oy = r.integers(0, n), r.integers(0, m)
            xi, yi = (c.gx + np.arange(c.W) + ox) % n, (c.gy + np.arange(c.H) + oy) % m
            if i == 1:
                xi = n - 1 - xi
            if i == 2:
                yi = m - 1 - yi
            w = np.exp(np.clip(sharp * c.noise(size * .8, 3, seed * 10 + i), -30, 30))[..., None]
            out += d[yi][:, xi] * w
            ws += w
        return out / ws


def crop(c, m, pad=8):
    """Slices of the part of the canvas where a mask is set, and a fresh canvas for it."""
    y, x = np.where(m.any(1))[0], np.where(m.any(0))[0]
    if not len(y):
        return None
    f = lambda a, b, n: (max(0, (a - pad) // 4 * 4), min(n, -(-(b + pad + 1) // 4) * 4))      # whole blocks of four, see Canvas.noise
    (a, b), (l, r) = f(y[0], y[-1], c.H), f(x[0], x[-1], c.W)
    k = Canvas(r - l, b - a, c.x0 + l * c.px, c.y0 + a * c.px, c.px, c.gx + l, c.gy + a, c.seed)
    return (slice(a, b), slice(l, r)), k


def lay(c, w, k, m):
    """Blend canvas k onto the window w of c with mask m."""
    c.rgb[w] += (k.rgb - c.rgb[w]) * m[..., None]
    for n in ("h", "gloss", "refl", "water", "dirt"):
        a = getattr(c, n)
        a[w] += (getattr(k, n) - a[w]) * m


def pin(rgb, target, m, px, size=3.5, strength=.85):
    """Give a painted surface the large-scale color of the aerial photo without touching its detail."""
    f = max(1, int(size / px / 8))
    s = (max(1, rgb.shape[1] // f), max(1, rgb.shape[0] // f))
    w = cv2.resize(m, s, interpolation=cv2.INTER_AREA)[..., None] + 1e-4
    q = lambda a: cv2.GaussianBlur(cv2.resize(a * m[..., None], s, interpolation=cv2.INTER_AREA), (0, 0), 4) / np.maximum(cv2.GaussianBlur(w, (0, 0), 4)[..., None], 1e-4)
    k = np.clip(q(target) / np.maximum(q(rgb), .02), .55, 1.7) ** strength
    rgb *= cv2.resize(k, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)


def distance(c, poly):
    """Signed distance to the outline (inside is positive), in meters."""
    f = 4
    k = Canvas(c.W // f, c.H // f, c.x0, c.y0, c.px * f)
    b = (k.area(poly) > .5).astype(np.uint8)
    d = (cv2.distanceTransform(np.pad(b, 1, mode="edge"), cv2.DIST_L2, 5) - cv2.distanceTransform(np.pad(1 - b, 1, mode="edge"), cv2.DIST_L2, 5))[1:-1, 1:-1]
    return cv2.resize(np.clip(d * f * c.px, -999, 999), (c.W, c.H), interpolation=cv2.INTER_CUBIC)     # clipped: there may be no edge at all


def edge(c, polys, rough=.12, wide=.10, seed=30, clean=False):
    """Mask of polygons, plus the distance to the edge from inside, in meters. A clean edge wanders a little; any other crumbles."""
    a = c.area(polys)
    b = (a > .5).astype(np.uint8)
    if not b.any():
        return a, a
    f = 2
    s = cv2.resize(b, (c.W // f, c.H // f), interpolation=cv2.INTER_NEAREST)
    d = (cv2.distanceTransform(s, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - s, cv2.DIST_L2, 5)) * f * c.px
    d = cv2.resize(d, (c.W, c.H), interpolation=cv2.INTER_LINEAR)
    d = d + rough * (c.noise(2.6, 2, seed) + .22 * c.noise(.2, 3, seed + 1) if clean else c.noise(1.1, 5, seed) + .5 * c.noise(.14, 3, seed + 1))
    return smooth(d, -wide / 2, wide / 2).astype(np.float32), d


# ---------------------------------------------------------------- soil
def dirt(c, L):
    """Dry, graded, tan soil, packed smooth beside the pavement; thin dead grass grows where the aerial photo is yellow."""
    base = L.map(c, L.g)
    n1, n2, n3 = c.noise(2.6, 5, 61), c.noise(.35, 4, 62), c.noise(.9, 4, 63, sx=1.6)
    q = smooth(n1, -.7, .9)[..., None]
    packed = np.exp(-np.maximum(-distance(c, site.PAVED), 0) / 1.3)
    d = np.maximum(L.grain(c, "Ground079S", 1) * q + L.grain(c, "Ground103", 2) * (1 - q), .05) ** (.80 - .30 * packed)[..., None]
    c.rgb[:] = base * d * (1 + .022 * n2 + .025 * n3)[..., None]
    yellow = np.clip((base[..., 0] + base[..., 1]) / 2 / base[..., 2] - 1.20, 0, .3) / .3
    # grass: short dry straws lying in two directions, thickening gradually instead of in clumps
    tuft = .55 * c.noise(.30, 3, 64) + 1.0 * c.noise(1.9, 4, 65) - 1.1 * packed
    g = smooth(tuft + 1.9 * yellow, .6, 3.4)
    blade = np.maximum(c.noise(.05, 2, 66, sx=.5, sy=2.4), c.noise(.05, 2, 67, sx=2.4, sy=.5)) - .5
    c.mix(np.clip(base * np.array((1.03, 1.0, .90), np.float32) * (1 + .13 * blade)[..., None], 0, 1), g * .62)
    c.h += (.0030 * n2 + .0045 * n3) * (1 - .6 * packed) + .006 * (d[..., 1] - 1) + .004 * g * (1 + .8 * blade)
    c.gloss[:] = .10
    c.refl[:] = .035
    c.water[:] = np.clip(.30 + .10 * n1, 0, 1)
    c.dirt[:] = .25


# ---------------------------------------------------------------- asphalt
def asphalt(c, L, polys, F, tone, cover, target, weak=.35, rough=.12, seams="seams", wide=.10, coarse=.35, rim=.9, mottle=(.10, .05), patch=1.0, streak=.020, gain=ASPHALT, clean=False, reach=.8):
    """Old bituminous paving: worn stones, paving seams, crack nets, patches, and sand lying on it.

    tone: color of the bare surface; cover: function(canvas, distance) giving the amount of sand;
    target: color map whose large-scale tones the result takes over (or None); gain: brightness of the bare surface, sand keeps its own;
    clean: a laid edge that ends in a line, with dust no further in than reach."""
    m0, d0 = edge(c, polys, rough, wide, clean=clean)
    cw = crop(c, m0 > .004)
    if cw is None:
        return
    w, k = cw
    m, dist = m0[w], d0[w]
    big, mid, fine = k.noise(5, 5, 71), k.noise(.8, 4, 72), k.noise(.10, 3, 73)
    g = L.grain(k, "Asphalt031", 3)
    r = L.grain(k, "Gravel043", 4)
    q = np.clip(coarse + .30 * mid, 0, 1)[..., None]
    base = np.array(tone, np.float32) / 255 if np.ndim(tone) == 1 else L.map(k, tone)
    k.rgb[:] = base * (g ** .75 * (1 - q) + r ** .85 * q)
    k.mul(1 + .035 * big + .035 * mid + .02 * fine)
    k.mul(1 + streak * k.noise(2.5, 4, 81, sx=9, sy=.35))   # faint paver streaks along the runway axis
    for x, y, a, b, rot, u in F["patch"]:                # repairs, darker or paler than what surrounds them
        s = affinity.rotate(box(x - a / 2, y - b / 2, x + a / 2, y + b / 2), rot * 57.3)
        pm = k.area(s)
        if pm.any():
            pm = pm * (.8 + .1 * np.clip(mid, -2, 2)) * patch
            k.mul(1 - pm * (.20 if u < .6 else -.10))
            e = k.area(s.buffer(.035).difference(s.buffer(-.02)))
            k.mix((58, 55, 51), e * (.30 + .18 * np.clip(k.noise(.4, 3, 82), -1.5, 1.8)))
            k.h += pm * .005
    d1 = cells(k, .40, 5, scale=1)
    zone = smooth(k.noise(4.2, 4, 75) + weak * 2, .75, 2.0)  # alligator cracking only where the base is weak
    net = (1 - smooth(d1, .25 * k.px, .9 * k.px + .006)) * zone * smooth(k.noise(.9, 3, 83), -1.9, -.4)
    d2 = cells(k, 3.4, 6, sx=1.7, bend=.13)
    net = np.maximum(net, (1 - smooth(d2, .002, .5 * k.px + .012)) * smooth(k.noise(8, 3, 76) + weak, -.3, 1.2) * smooth(k.noise(2.2, 3, 84), -.7, .7) * .80)
    ln = k.lines(F[seams], 1) * (.70 + .22 * np.clip(k.noise(.5, 3, 85), -1.6, 1.4))
    ln = np.maximum(ln, cv2.GaussianBlur(ln, (0, 0), 1.0) * .8)
    seal = cv2.GaussianBlur(k.lines(F["aseals"], 2), (0, 0), .8) * (.85 + .15 * np.clip(mid, -2, 1))
    fill = smooth(k.noise(1.1, 4, 77), -.4, .9)          # some cracks are packed with soil
    crack = np.maximum(net, ln)
    k.mul(1 - .13 * np.clip(cv2.GaussianBlur(crack, (0, 0), 3.5) * 2.4, 0, 1))
    k.mix((44, 42, 39), crack * .72 * (1 - .6 * fill))
    k.mix((168, 152, 126), crack * fill * .45)
    k.mix((43, 43, 43), seal * .72)
    weeds = smooth(k.noise(.12, 3, 78), 1.1, 2.0) * smooth(cv2.GaussianBlur(crack, (0, 0), 4), .12, .4) * smooth(dist, 6, 1)
    k.mix((132, 124, 80), weeds * .8)
    k.h += -.006 * crack + .0012 * fine + .003 * mid + .006 * (g[..., 0] - 1) + .010 * weeds
    # sand: thin film first, then drifts that hide the surface
    soil = L.map(k, L.g)
    cov = cover(k, dist) + mottle[0] * k.noise(6.5, 6, 79, sx=1.6) + mottle[1] * k.noise(.5, 4, 80, sx=2.2) + rim * np.exp(-np.maximum(dist, 0) / reach) * (1 + (.45 * np.clip(mid, -1.6, 1.6) if clean else 0))
    cov = smooth(cov, .08, 1.05)
    sand = soil * 1.03 * L.grain(k, "Ground079S", 1) ** .9
    k.mix(sand, cov * .88)
    k.h += .004 * cov
    if target is not None:
        pin(k.rgb, L.map(k, target), m, k.px)
    k.mul(1 - (1 - gain) * (1 - .88 * cov))
    k.gloss[:] = np.clip(.235 + .02 * mid + .08 * seal - .13 * cov, .05, .6)
    k.refl[:] = .04
    k.water[:] = np.clip(.26 + .10 * big + .6 * crack, 0, 1)
    k.dirt[:] = np.clip(.04 + .3 * cov, 0, 1)
    for x, y, rr, a in F["oil"]:
        b = k.blob(x, y, rr)
        if b:
            v, d = b
            o = (1 - smooth(d + .20 * mid[v] + .12 * fine[v], .30, 1.05)) * a
            k.rgb[v] += (np.array((46, 42, 37), np.float32) / 255 - k.rgb[v]) * o[..., None]
            k.gloss[v] += .22 * o
    if clean:                                            # the mat stands a little proud of the soil and throws a thin shadow
        k.h += .010
    lay(c, w, k, m)
    if clean:
        c.rgb[w] *= (1 - .26 * np.exp(-np.maximum(-dist, 0) / .025) * (1 - m))[..., None]


# ---------------------------------------------------------------- concrete
def concrete(c, L, F, mask, aged):
    """Broom-finished 20 ft slabs. Their tones come from the aerial photo, their wear from F."""
    cw = crop(c, mask > .004)
    if cw is None:
        return np.zeros_like(mask), np.zeros_like(mask)
    w, k = cw
    m = mask[w]
    s, y = k.x, k.y
    tp = (y - site.centre(s)).astype(np.float32)
    R = site.M["runway"]
    LANE, SLAB = R["lane_width"], R["slab_length"]
    lane = np.clip(np.floor((tp + 1.5 * LANE) / LANE), 0, 2).astype(np.int32)
    J = np.broadcast_to(np.clip(np.floor((s + 35.6) / SLAB).astype(np.int32), 0, L.lane.shape[1] - 1), lane.shape)
    tone = 1 + (L.lane[lane, J] - 1) * .9 + .012 * F["tone"][lane, J]
    warm = .006 * F["warm"][lane, J]
    big, mid, fine = k.noise(3.2, 5, 11), k.noise(.45, 4, 12), k.noise(.07, 2, 13)
    broom = k.noise(.55, 3, 14, sx=.055, sy=1.0)         # brush marks run across the runway
    k.rgb[:] = np.array((192, 187, 176), np.float32) / 255
    k.mul((tone * (1 + .020 * big + .018 * mid + .012 * fine + .016 * broom)).astype(np.float32))
    k.rgb *= L.grain(k, "Concrete048", 5) ** .8 * L.grain(k, "Asphalt031", 6) ** .22
    k.rgb[..., 0] *= 1 + warm
    k.rgb[..., 2] *= 1 - warm
    k.mix((150, 141, 125), smooth(k.noise(1.5, 5, 15), .8, 2.2) * .26)       # damp and mildew blotches
    k.mix((206, 203, 195), smooth(k.noise(2.2, 5, 16, sy=2.2), .9, 2.2) * .30)     # pale laitance
    run = k.noise(1.3, 5, 17, sx=.22, sy=2.6)            # water runs off sideways
    k.mix((146, 135, 117), smooth(run, .8, 2.4) * (.08 + .20 * smooth(np.abs(tp), 2, 9)))
    k.mix((122, 114, 102), smooth(k.noise(.045, 2, 18), 2.0, 2.7) * .5)      # pop-outs
    # joints
    cov = lambda d, q: np.clip((q / 2 + c.px / 2 - d) / c.px, 0, 1) * min(1, q / c.px)
    ds = np.abs((s + 35.6 + SLAB / 2) % SLAB - SLAB / 2)
    dl = np.minimum(np.abs(tp - LANE / 2), np.abs(tp + LANE / 2))
    joint = np.maximum(np.broadcast_to(cov(ds, .015), tp.shape), cov(dl, .018))
    vary = .72 + .20 * np.clip(k.noise(.6, 4, 19), -1.6, 1.4)
    dusty = smooth(k.noise(1.7, 4, 20), .1, 1.4)
    halo = np.exp(-np.minimum(ds, dl) / .075) * np.clip(.15 + .08 * k.noise(.5, 4, 21), 0, .5)
    k.mix((120, 111, 98), halo)
    k.mix((46, 45, 43), joint * vary * (1 - .55 * dusty))
    k.mix((156, 138, 111), joint * dusty * .5)
    k.h += -.006 * joint - .0008 * broom - .0006 * fine
    # cracks
    cr = k.lines(F["cracks"], 1) * (.58 + .2 * np.clip(k.noise(.35, 3, 22), -1.5, 1.5))
    k.mix((130, 121, 106), cv2.GaussianBlur(cr, (0, 0), 3.0) * .8)
    k.mix((62, 58, 52), cr * .82)
    se = np.clip(cv2.GaussianBlur(k.lines(F["seals"], 2), (0, 0), .7), 0, 1) * smooth(k.noise(.25, 3, 24), -1.9, -.2)
    k.mix((46, 46, 45), se * .85)
    k.h += -.004 * cr + .002 * se
    chips = np.zeros_like(cr)
    for x, t, r, q in F["chips"]:
        b = k.blob(x, t, r)
        if b:
            v, d = b
            p = 1 - smooth(d + .30 * fine[v] + .16 * mid[v], .70, .98)
            k.rgb[v] += (np.array((138, 129, 114) if q < .7 else (100, 94, 85), np.float32) / 255 * (1 + .10 * fine[v][..., None]) - k.rgb[v]) * p[..., None] * .8
            chips[v] = np.maximum(chips[v], p)
    k.h -= .009 * chips
    for x, _, l, a, b, q in F["mend"]:                   # mortar repairs along the joints
        t = site.centre(x) - 1.5 * LANE + l * LANE
        g = box(x - a / 2, t - b * (.5 if 0 < l < 3 else (0 if l == 0 else 1)), x + a / 2, t + b * (.5 if 0 < l < 3 else (1 if l == 0 else 0)))
        p = k.area(g)
        if p.any():
            k.mix((164, 160, 152) if q < .5 else (144, 142, 137), p * (.75 + .06 * np.clip(mid, -2, 2)))
            k.mix((90, 84, 75), k.area(g.buffer(.012).difference(g.buffer(-.014))) * .6)
    k.gloss[:] = np.clip(.245 + .02 * mid + .10 * se - .08 * chips, .05, .6)
    k.refl[:] = .04
    k.water[:] = np.clip(.21 + .055 * big + .9 * joint + .8 * cr + .5 * chips, 0, 1)
    k.dirt[:] = np.clip(.03 + .04 * smooth(mid, .4, 2), 0, 1)
    if aged is not None and aged[w].any():               # the turn pad past RWY 22 is older and dustier
        g = aged[w]
        k.mix((164, 153, 132), g * np.clip(.52 + .14 * k.noise(2.4, 5, 23), 0, 1))
        k.mix((88, 80, 67), (1 - smooth(cells(k, 2.1, 9), .004, .02)) * g * .6)
    k.rgb *= CONCRETE
    lay(c, w, k, m)
    J2, C2 = np.zeros_like(mask), np.zeros_like(mask)
    J2[w], C2[w] = joint * m, cr * m
    return J2, C2

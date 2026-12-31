"""Ground colours in runway axes, from the public-domain USDA NAIP aerial photo.

Trees, buildings, aircraft and vehicles are taken out with the help of the lidar
heights and the gaps are filled from their surroundings, so the picture can be
used as a plain colour map under the modelled surfaces.
    python build/aerial.py NAIP.png LIDAR.npy OUT.npz
"""
import sys

import cv2
import numpy as np

import geo
import site_plan as site

S0, T0, PX, W, H = -64.0, -114.0, .25, 4208, 2104       # 1052 x 526 m
UTM = (367700, 3697400, .6)                             # west edge, north edge, metres per pixel of the picture
SHIFT = (2.05, -.57)                                    # aerial to lidar, measured on the runway bars and edges
GAIN = np.array((.854, .797, .777), np.float32)         # takes out the picture's cyan cast; new concrete becomes 181 / 177 / 167


def fill(img, ok):
    """Fill the gaps of an image from coarser and coarser copies of itself."""
    w = ok.astype(np.float32)[..., None]
    L = [(img * w, w)]
    while min(L[-1][0].shape[:2]) > 4:
        a, b = L[-1]
        s = (max(1, a.shape[1] // 2), max(1, a.shape[0] // 2))
        f = lambda q: cv2.resize(cv2.GaussianBlur(q, (0, 0), 1.0), s, interpolation=cv2.INTER_AREA).reshape(s[1], s[0], -1)
        L.append((f(a), f(b)))
    out = L[-1][0] / np.maximum(L[-1][1], 1e-6)
    for a, b in L[-2::-1]:
        up = cv2.resize(out, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_LINEAR).reshape(a.shape)
        k = np.clip(b, 0, 1)
        out = np.where(b > 1e-4, a / np.maximum(b, 1e-4), 0) * k + up * (1 - k)
    return out


def mask(polys):
    m = np.zeros((H, W), np.uint8)
    for g in polys:
        for q in getattr(g, "geoms", [g]):
            f = lambda r: np.round((np.asarray(r.coords) - (S0, T0)) / PX).astype(np.int32)
            t = np.zeros_like(m)
            cv2.fillPoly(t, [f(q.exterior)], 1)
            for r in q.interiors:
                cv2.fillPoly(t, [f(r)], 0)
            m |= t
    return m > 0


def main(naip, lidar, out):
    s, t = np.meshgrid(S0 + (np.arange(W) + .5) * PX, T0 + (np.arange(H) + .5) * PX)
    e, n = site.en(s, t)
    X, Y = geo.en2utm(e.ravel() - SHIFT[0], n.ravel() - SHIFT[1])
    mx, my = ((np.asarray(X) - UTM[0]) / UTM[2] - .5).reshape(H, W).astype(np.float32), ((UTM[1] - np.asarray(Y)) / UTM[2] - .5).reshape(H, W).astype(np.float32)
    src = cv2.imread(naip)[..., ::-1].astype(np.float32)
    I = cv2.remap(src, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    seen = (mx > 1) & (my > 1) & (mx < src.shape[1] - 2) & (my < src.shape[0] - 2)
    I = np.clip(I, 1, 255) * GAIN
    lum = I.mean(2)
    # height of everything above the ground
    d = np.load(lidar, mmap_mode="r")
    q = np.asarray(d[:, :4])
    ps, pt = geo.to_rwy(q[:, 0], q[:, 1])
    i, j = ((ps - S0) / PX).astype(int), ((pt - T0) / PX).astype(int)
    k = (i >= 0) & (i < W) & (j >= 0) & (j < H) & (q[:, 3] != 7)
    i, j, z, c = i[k], j[k], q[k, 2], q[k, 3]
    r = 8
    g = np.zeros((H // r + 1, W // r + 1), np.float32)
    cnt = np.zeros_like(g)
    m = c == 2
    np.add.at(g, (j[m] // r, i[m] // r), z[m])
    np.add.at(cnt, (j[m] // r, i[m] // r), 1)
    g = fill((g / np.maximum(cnt, 1))[..., None], cnt > 0)
    g = cv2.resize(g.reshape(H // r + 1, W // r + 1), ((W // r + 1) * r, (H // r + 1) * r), interpolation=cv2.INTER_LINEAR)
    dz = z - g[j, i]
    tall = np.zeros((H, W), np.uint8)
    b = (dz > .45) & (dz < 40)
    tall[j[b], i[b]] = 1
    tall = cv2.dilate(cv2.morphologyEx(tall, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 0
    paved = mask([site.APRON, site.DRIVE, *site.CONNECT, site.ROAD])
    concrete = mask([site.box(-38, -11.2, 959, 9.4), site.box(-38, -11, -15.5, 32), site.box(270, 0, 295, 15), site.box(490, 0, 515, 15), site.box(925, -11, 959, 32)])
    med = cv2.medianBlur(np.clip(cv2.resize(lum, (W // 4, H // 4), interpolation=cv2.INTER_AREA), 0, 255).astype(np.uint8), 61)
    med = cv2.resize(med.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    odd = (lum < med - 26) | (lum > med + 30) | (I[..., 1] > I[..., 0] + 2)
    odd = cv2.dilate(cv2.morphologyEx(odd.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    near = cv2.dilate((paved | concrete).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    ground = fill(I, seen & ~tall & ~odd & ~near)
    core = cv2.erode(paved.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    dark = mask([site.APRON, *site.CONNECT])             # aircraft and shadows on the asphalt
    bright = cv2.dilate((dark & ((lum > 150) | (lum < 80)) | (paved & ~dark & (lum > 185))).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    paving = fill(I, seen & core & ~bright & ~tall)
    paving = cv2.GaussianBlur(paving, (0, 0), 2.0)
    # the picture's compression leaves green and pink blotches: keep its brightness, calm its hue
    hue = lambda a, sig: cv2.GaussianBlur(a, (0, 0), sig) / cv2.GaussianBlur(a.mean(2), (0, 0), sig)[..., None]
    mean = np.median(hue(ground, 40)[mask([site.PLATEAU])], axis=0)
    h = hue(ground, 28)
    ground = ground.mean(2)[..., None] * (mean + (h - mean) * .55)
    paving = paving.mean(2)[..., None] * np.array((1.045, 1.012, .943), np.float32)
    # tone of every slab of the new concrete, three lanes
    rw = site.M["runway"]
    N = int((960 + 35.6) / rw["slab_length"])
    lane = np.full((3, N), np.nan)
    for a in range(N):
        for q in range(3):
            s0 = -35.6 + (a + .5) * rw["slab_length"]
            t0 = site.centre(s0) + (q - 1) * rw["lane_width"]
            x, y, h = int((s0 - S0) / PX), int((t0 - T0) / PX), int(2.1 / PX)
            p = lum[y - h:y + h, x - h:x + h]
            v = np.percentile(p, 35)
            if p.max() - np.median(p) < 14:              # no paint inside
                lane[q, a] = v
    base = np.nanmedian(lane)
    for q in range(3):
        x = np.arange(N)
        ok = np.isfinite(lane[q]) & (np.abs(lane[q] - base) < 22)
        lane[q] = np.interp(x, x[ok], lane[q][ok])
    np.savez_compressed(out, ground=np.clip(ground, 0, 255).astype(np.uint8), paving=np.clip(paving, 0, 255).astype(np.uint8), lane=(lane / base).astype(np.float32), seen=seen)
    print("ground mean", ground[seen].mean(0).round(), "paving mean", paving[core].mean(0).round(), "slab tone spread %.3f" % (lane / base).std(), "removed %.0f%%" % (100 * (tall | odd)[seen].mean()))
    return ground, paving


if __name__ == "__main__":
    main(*sys.argv[1:4])

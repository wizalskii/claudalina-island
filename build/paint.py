"""Painting tools for the pavement: seamless noise, cracks, worn paint, and texture output."""
import math
import subprocess
from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(4)


def smooth(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def _hash(i, j, seed):
    with np.errstate(over="ignore"):
        h = (i.astype(np.int64) * 374761393 + j.astype(np.int64) * 668265263 + int(seed) * 974711).astype(np.uint32)
        h = (h ^ (h >> 13)) * np.uint32(1274126177)
        h = (h ^ (h >> 16)) * np.uint32(2246822519)
        return (h ^ (h >> 15)).astype(np.float32) / np.float32(4294967295)


class Canvas:
    """A piece of ground: W x H pixels, x0/y0 = metres at its first column/row, px = metres per pixel.

    gx, gy place it in an endless pixel grid, so noise continues across neighbouring pieces."""

    def __init__(self, W, H, x0, y0, px, gx=0, gy=0, seed=0):
        self.W, self.H, self.x0, self.y0, self.px, self.gx, self.gy, self.seed = W, H, x0, y0, px, gx, gy, seed
        self.x = (x0 + (np.arange(W, dtype=np.float32) + .5) * px)[None, :]
        self.y = (y0 + (np.arange(H, dtype=np.float32) + .5) * px)[:, None]
        z = lambda v=0.0: np.full((H, W), v, np.float32)
        self.rgb = np.zeros((H, W, 3), np.float32)
        self.a, self.h = z(1), z()                       # opacity, height in metres
        self.gloss, self.refl = z(.24), z(.04)
        self.water, self.dirt = z(.2), z(.03)

    # ---- noise: roughly zero mean, unit spread
    def lattice(self, cx, cy, seed, f=1):
        cx, cy = max(1, int(cx)), max(1, int(cy))
        gx, gy, W, H = self.gx // f, self.gy // f, self.W // f, self.H // f
        i0, i1 = gx // cx - 2, (gx + W) // cx + 3
        j0, j1 = gy // cy - 2, (gy + H) // cy + 3
        v = _hash(np.arange(i0, i1)[None, :], np.arange(j0, j1)[:, None], seed + self.seed * 7919)
        if cx > 1 or cy > 1:
            v = cv2.resize(v, ((i1 - i0) * cx, (j1 - j0) * cy), interpolation=cv2.INTER_CUBIC)
        ox, oy = gx - i0 * cx, gy - j0 * cy
        return v[oy:oy + H, ox:ox + W]

    def noise(self, cell, octaves=4, seed=1, sx=1.0, sy=1.0, gain=.55):
        out, amp, tot2, low = np.zeros((self.H, self.W), np.float32), 1.0, 0.0, None
        for o in range(octaves):
            cx, cy = cell * sx / self.px / 2 ** o, cell * sy / self.px / 2 ** o
            if max(cx, cy) < 1:
                break
            if min(cx, cy) >= 14:                        # broad waves are worked out at a quarter of the resolution
                v = self.lattice(round(cx / 4), round(cy / 4), seed * 131 + o, 4)
                low = (v - .5) * amp if low is None else low + (v - .5) * amp
            else:
                out += (self.lattice(round(max(cx, 1)), round(max(cy, 1)), seed * 131 + o) - .5) * amp
            tot2 += (amp * .215) ** 2
            amp *= gain
        if low is not None:
            out += cv2.resize(low, (self.W, self.H), interpolation=cv2.INTER_LINEAR)
        return out / math.sqrt(tot2) if tot2 else out

    def grain(self, seed=1):
        """Per-pixel speckle."""
        r = np.random.default_rng((self.seed, seed, self.gx, self.gy)[0:4])
        return r.standard_normal((self.H, self.W), np.float32)

    # ---- colour
    def mix(self, col, a):
        a = np.asarray(a, np.float32)
        a = a[..., None] if a.ndim == 2 else a
        c = np.asarray(col, np.float32) / 255 if np.ndim(col) == 1 else col
        self.rgb += (c - self.rgb) * a

    def mul(self, k):
        self.rgb *= k[..., None] if np.ndim(k) == 2 else k

    # ---- shapes, in metres
    def pix(self, p):
        p = np.asarray(p, float)
        return np.round(np.column_stack([(p[:, 0] - self.x0) / self.px - .5, (p[:, 1] - self.y0) / self.px - .5]) * 16).astype(np.int32)

    def area(self, polys):
        """Soft-edged mask of shapely polygons."""
        m = np.zeros((self.H, self.W), np.uint8)
        for g in polys if isinstance(polys, (list, tuple)) else [polys]:
            for q in getattr(g, "geoms", [g]):
                if q.is_empty or not hasattr(q, "exterior"):
                    continue
                b = q.bounds
                if b[2] < self.x0 or b[0] > self.x0 + self.W * self.px or b[3] < self.y0 or b[1] > self.y0 + self.H * self.px:
                    continue
                if q.interiors:
                    t = np.zeros_like(m)
                    cv2.fillPoly(t, [self.pix(q.exterior.coords)], 255, cv2.LINE_AA, 4)
                    for r in q.interiors:
                        cv2.fillPoly(t, [self.pix(r.coords)], 0, cv2.LINE_AA, 4)
                    m = np.maximum(m, t)
                else:
                    cv2.fillPoly(m, [self.pix(q.exterior.coords)], 255, cv2.LINE_AA, 4)
        return m.astype(np.float32) / 255

    def lines(self, paths, width_px=1):
        """Mask of polylines: [(points, strength), ...]."""
        m = np.zeros((self.H, self.W), np.uint8)
        for p, s in paths:
            q = self.pix(p)
            if q[:, 0].max() < -64 or q[:, 0].min() > (self.W + 4) * 16 or q[:, 1].max() < -64 or q[:, 1].min() > (self.H + 4) * 16:
                continue
            t = np.clip(int(255 * s), 0, 255)
            cv2.polylines(m, [q], False, int(t), width_px, cv2.LINE_AA, 4)
        return m.astype(np.float32) / 255

    def blob(self, x, y, r):
        """Window and soft radial mask around a point, or None when it is off this piece."""
        k = int(r / self.px * 1.6) + 2
        cx, cy = int((x - self.x0) / self.px), int((y - self.y0) / self.px)
        a, b, c, d = max(0, cx - k), min(self.W, cx + k), max(0, cy - k), min(self.H, cy + k)
        if a >= b or c >= d:
            return None
        dx, dy = (np.arange(a, b) + .5) * self.px + self.x0 - x, (np.arange(c, d) + .5) * self.px + self.y0 - y
        return (slice(c, d), slice(a, b)), np.hypot(dx[None, :], dy[:, None]).astype(np.float32) / r

    # ---- output
    def save(self, name, tmp, out, texconv, nscale=2, wscale=4, alpha=True):
        tmp, out = Path(tmp), Path(out)
        c = np.clip(self.rgb, 0, 1)
        img = np.dstack([c[..., 2], c[..., 1], c[..., 0], np.clip(self.a, 0, 1)])
        cv2.imwrite(str(tmp / f"{name}.png"), (img * 255 + .5).astype(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 1])
        r = subprocess.run([texconv, "-nologo", "-y", "-dx9", "-f", "BC3_UNORM" if alpha else "BC1_UNORM", "-m", "0", "-o", str(out), str(tmp / f"{name}.png")],
                           capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(r.stdout + r.stderr)
        gx = cv2.Sobel(self.h, cv2.CV_32F, 1, 0, ksize=3, scale=1 / (8 * self.px))
        gy = cv2.Sobel(self.h, cv2.CV_32F, 0, 1, ksize=3, scale=1 / (8 * self.px))
        n = np.dstack([-gx, gy, np.ones_like(gx)])       # u runs right, v runs up the picture
        n /= np.linalg.norm(n, axis=2, keepdims=True)
        size = (self.W // nscale, self.H // nscale)
        n = cv2.resize(n, size, interpolation=cv2.INTER_AREA)
        n /= np.linalg.norm(n, axis=2, keepdims=True)
        g, f = cv2.resize(self.gloss, size, interpolation=cv2.INTER_AREA), cv2.resize(self.refl, size, interpolation=cv2.INTER_AREA)
        N = np.dstack([f, n[..., 1] * .5 + .5, n[..., 0] * .5 + .5, g])
        cv2.imwrite(str(out / f"{name}_NML.png"), (np.clip(N, 0, 1) * 255 + .5).astype(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 7])
        size = (self.W // wscale, self.H // wscale)
        w, d = cv2.resize(self.water, size, interpolation=cv2.INTER_AREA), cv2.resize(self.dirt, size, interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out / f"{name}_wm.png"), (np.clip(np.dstack([d, w * 1.05, w]), 0, 1) * 255 + .5).astype(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 7])


def bridge(rng, p0, p1, wobble=.12, step=.10):
    """Jagged crack from p0 to p1."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    L = np.linalg.norm(p1 - p0)
    n = max(3, int(L / step))
    t = np.linspace(0, 1, n)
    d = np.zeros(n)
    for f, a in ((3, 1.0), (7, .55), (17, .3), (41, .16)):
        k = np.interp(t * f, np.arange(f + 1), rng.normal(0, 1, f + 1))
        d += a * k
    d = (d - d[0] * (1 - t) - d[-1] * t) * wobble * min(1.6, math.sqrt(L / 4))
    u = (p1 - p0) / max(L, 1e-6)
    return p0 + np.outer(t, p1 - p0) + np.outer(d, [-u[1], u[0]])


def cells(c, size, seed, scale=2, jitter=.9, sx=1.0, bend=.16):
    """Distance to the nearest cell wall of a cracked-mud pattern, in metres (computed at lower resolution)."""
    W, H = c.W // scale, c.H // scale
    f = lambda q: cv2.resize(c.noise(size * .55, 4, seed * 7 + q), (W, H), interpolation=cv2.INTER_AREA) * bend      # crooked walls
    X = ((c.gx + (np.arange(W) + .5) * scale) * c.px / (size * sx)).astype(np.float32)[None, :] + f(1)
    Y = ((c.gy + (np.arange(H) + .5) * scale) * c.px / size).astype(np.float32)[:, None] + f(2)
    ix, iy = np.floor(X).astype(np.int32), np.floor(Y).astype(np.int32)
    f1, f2 = np.full((H, W), 9, np.float32), np.full((H, W), 9, np.float32)
    gx = np.arange(ix.min() - 1, ix.max() + 2)[None, :]
    gy = np.arange(iy.min() - 1, iy.max() + 2)[:, None]
    jx, jy = (_hash(gx, gy, seed * 17 + 3) - .5) * jitter + .5, (_hash(gx, gy, seed * 17 + 9) - .5) * jitter + .5
    kx, ky = ix - gx.min(), iy - gy.min()
    fx, fy = X - ix, Y - iy
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            d = np.hypot(jx[ky + b, kx + a] + a - fx, jy[ky + b, kx + a] + b - fy)
            m = d < f1
            f2 = np.where(m, f1, np.minimum(f2, d))
            f1 = np.where(m, d, f1)
    return cv2.resize((f2 - f1) * .5 * size, (c.W, c.H), interpolation=cv2.INTER_LINEAR)

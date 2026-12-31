"""Small modelling kit: every building here is built from these parts.

Frame: x = east, y = north, z = up, metres, relative to the object's own origin.
Faces are counter-clockwise seen from outside. Each face carries "metric" texture
coordinates in metres; faces are grouped into islands that are packed into one
texture, which Blender then bakes (see bake.py).
"""
import math

import mapbox_earcut as earcut
import numpy as np
from shapely.geometry import LineString, MultiPolygon, Polygon

NEAR, MID, FAR = 1, 2, 4
ALL = 7
Z = np.array([0.0, 0.0, 1.0])


def unit(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v) + 1e-12)


def newell(p):
    q = np.roll(p, -1, 0)
    return unit(((p[:, [1, 2, 0]] - q[:, [1, 2, 0]]) * (p[:, [2, 0, 1]] + q[:, [2, 0, 1]])).sum(0))


def axes_for(n):
    """Right-hand and up directions of a surface as seen from outside."""
    if abs(n[2]) > 0.95:
        u = np.array([1.0, 0, 0])
        u = unit(u - n * u.dot(n))
    else:
        u = unit(np.cross(Z, n))
    return u, np.cross(n, u)


class Frame:
    """Local frame of a wall: s to the right, z up, o outwards (seen from outside)."""

    def __init__(self, p0, p1, base=0.0):
        self.o = np.array([p0[0], p0[1], base], float)
        d = np.array([p1[0] - p0[0], p1[1] - p0[1], 0.0])
        self.len = float(np.linalg.norm(d))
        self.u = d / self.len
        self.n = np.array([self.u[1], -self.u[0], 0.0])

    def at(self, s, z, out=0.0):
        return self.o + self.u * s + Z * z + self.n * out

    def rot(self):
        return np.stack([self.u, -self.n, Z], 1)  # columns: along, inwards, up (right-handed)


class Kit:
    def __init__(self, seed=1):
        self.b = []            # blocks of triangles
        self.isl = []          # [umin, vmin, umax, vmax, density]
        self.mats, self._m = [], {}
        self.rng = np.random.default_rng(seed)
        self.trims = {}
        self.lights = []       # (x, y, z, watts, (r, g, b), kind)
        self.grp = 0           # object number, for sets that share one texture

    # ---- bookkeeping
    def mat(self, name):
        if name not in self._m:
            self._m[name] = len(self.mats)
            self.mats.append(name)
        return self._m[name]

    def island(self, dens=1.0):
        self.isl.append([1e9, 1e9, -1e9, -1e9, dens])
        return len(self.isl) - 1

    def add(self, pos, nrm, uv, mat, isl, lod=ALL, tint=(1, 1, 1), bake=True, export=True, rnd=None):
        """Triangles: pos (n,3,3), nrm (n,3,3), uv (n,3,2); isl int or (n,)."""
        n = len(pos)
        if not n:
            return
        isl = np.broadcast_to(np.asarray(isl), (n,))
        if bake:
            for i in np.unique(isl):
                q = uv[isl == i].reshape(-1, 2)
                r = self.isl[i]
                r[0], r[1] = min(r[0], q[:, 0].min()), min(r[1], q[:, 1].min())
                r[2], r[3] = max(r[2], q[:, 0].max()), max(r[3], q[:, 1].max())
        self.b.append(dict(pos=np.asarray(pos, float), nrm=np.asarray(nrm, float), uv=np.asarray(uv, float),
                           mat=np.full(n, self.mat(mat)), isl=isl.astype(int), lod=np.full(n, lod),
                           tint=np.broadcast_to(np.asarray(tint, float), (n, 3)).copy(),
                           rnd=np.full(n, self.rng.random() if rnd is None else rnd) if np.ndim(rnd) == 0 else np.asarray(rnd),
                           bake=np.full(n, bake), export=np.full(n, export), grp=np.full(n, self.grp)))

    # ---- faces
    def face(self, pts, mat, uv=None, isl=None, lod=ALL, dens=1.0, tint=(1, 1, 1), nrm=None, holes=(), jitter=False,
             trim=None, grain=None, export=True):
        p = np.asarray(pts, float)
        n = newell(p)
        rings = [p] + [np.asarray(h, float) for h in holes]
        allp = np.vstack(rings)
        u, v = axes_for(n)
        if grain is not None:                      # run the texture's u along the timber
            u = unit(np.asarray(grain, float) - n * np.dot(grain, n))
            v = np.cross(n, u)
        if uv is None:
            uv = np.column_stack([allp @ u, allp @ v])
            if jitter:
                uv = uv + self.rng.random(2) * 7
        uv = np.asarray(uv, float)
        if len(allp) == 3:
            t = np.array([[0, 1, 2]])
        elif len(allp) == 4 and not holes:
            t = np.array([[0, 1, 2], [0, 2, 3]])
        else:
            a2 = np.column_stack([allp @ u, allp @ v])
            t = earcut.triangulate_float64(a2, np.cumsum([len(r) for r in rings]).astype(np.uint32)).reshape(-1, 3).astype(int)
            e = np.cross(allp[t[:, 1]] - allp[t[:, 0]], allp[t[:, 2]] - allp[t[:, 0]]) @ n
            t = np.where((e < 0)[:, None], t[:, [0, 2, 1]], t)
        N = np.broadcast_to(n, (len(allp), 3)) if nrm is None else np.asarray(nrm, float)
        if trim is not None:
            isl, uv, bake = self._trim_uv(trim, uv)
        else:
            bake = True
            isl = self.island(dens) if isl is None else isl
        self.add(allp[t], N[t], uv[t], mat, isl, lod, tint, bake, export)
        return isl

    # Trim strips: one baked strip of a material shared by all small pieces of it
    def make_trim(self, name, mat, w=3.0, h=0.5, dens=1.0):
        i = self.island(dens)
        k = len(self.trims)
        o = np.array([k * 8.0 - 40, -60.0, -40.0])
        p = np.array([o, o + [w, 0, 0], o + [w, h, 0], o + [0, h, 0]])
        uv = np.array([[0, 0], [w, 0], [w, h], [0, h]], float)
        self.trims[name] = (i, w, h)
        self.add(p[[[0, 1, 2], [0, 2, 3]]], np.tile(Z, (2, 3, 1)), uv[[[0, 1, 2], [0, 2, 3]]], mat, i, 0, export=False)

    def _trim_uv(self, name, uv):
        i, w, h = self.trims[name]
        uv = uv - uv.min(0)
        s = uv.max(0)
        if s[0] < s[1]:
            uv, s = np.column_stack([uv[:, 1], s[0] - uv[:, 0]]), s[::-1]
        k = np.minimum(1.0, np.array([w, h]) * .98 / np.maximum(s, 1e-6))
        s = s * k
        return i, uv * k + self.rng.random(2) * (np.array([w, h]) - s), False

    def box(self, c, size, R=None, mat="wood", skip="", lod=ALL, dens=1.0, tint=(1, 1, 1), trim=None, taper=1.0):
        """Box centred at c. Faces to leave out: x X y Y z Z (capital = plus side)."""
        R = np.eye(3) if R is None else np.asarray(R, float)
        h = np.asarray(size, float) / 2
        g = R[:, int(np.argmax(size))]
        c = np.asarray(c, float)
        t = lambda x, y, z: c + R @ (np.array([x, y, z]) * h * (np.array([taper, taper, 1]) if z > 0 else 1))
        F = {"x": [(-1, 1, -1), (-1, -1, -1), (-1, -1, 1), (-1, 1, 1)], "X": [(1, -1, -1), (1, 1, -1), (1, 1, 1), (1, -1, 1)],
             "y": [(-1, -1, -1), (1, -1, -1), (1, -1, 1), (-1, -1, 1)], "Y": [(1, 1, -1), (-1, 1, -1), (-1, 1, 1), (1, 1, 1)],
             "z": [(-1, 1, -1), (1, 1, -1), (1, -1, -1), (-1, -1, -1)], "Z": [(-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]}
        for k, q in F.items():
            if k not in skip:
                self.face([t(*a) for a in q], mat, lod=lod, dens=dens, tint=tint, grain=g, trim=trim, jitter=True)

    def beam(self, a, b, w, h, mat="wood", up=Z, **k):
        """Timber from a to b, w wide and h high."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        d = unit(b - a)
        side = unit(np.cross(up if abs(d @ up) < .99 else np.array([1.0, 0, 0]), d))
        self.box((a + b) / 2, (np.linalg.norm(b - a), w, h), np.stack([d, side, np.cross(d, side)], 1), mat, **k)

    def tube(self, pts, r, mat="metal", n=8, lod=ALL, dens=1.0, trim=None, caps=False, tint=(1, 1, 1)):
        """Round bar through the points; r may be one radius or one per point."""
        P = np.asarray(pts, float)
        r = np.broadcast_to(np.asarray(r, float), (len(P),))
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        d = np.gradient(P, axis=0) if len(P) > 2 else np.repeat((P[1] - P[0])[None], 2, 0)
        a = np.linspace(0, 2 * math.pi, n + 1)
        ring, nn = [], []
        s = None
        for q, dd, rr in zip(P, d, r):
            dd = unit(dd)
            s = unit(np.cross(dd, Z if abs(dd[2]) < .95 else np.array([1.0, 0, 0]))) if s is None else unit(s - dd * s.dot(dd))
            t = np.cross(dd, s)
            o = np.outer(np.cos(a), s) + np.outer(np.sin(a), t)
            ring.append(q + o * rr)
            nn.append(o)
        ring, nn = np.array(ring), np.array(nn)
        uu = a * max(r.max(), 1e-3)
        pos, nrm, uv = [], [], []
        for i in range(len(P) - 1):
            for j in range(n):
                q = [(i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)]
                for t in ((0, 1, 2), (0, 2, 3)):
                    pos.append([ring[q[k]] for k in t])
                    nrm.append([nn[q[k]] for k in t])
                    uv.append([(L[q[k][0]], uu[q[k][1]]) for k in t])
        uv = np.array(uv)
        if trim:
            isl, f, bake = self._trim_uv(trim, uv.reshape(-1, 2))
            uv = f.reshape(uv.shape)
        else:
            isl, bake = self.island(dens), True
        self.add(np.array(pos), np.array(nrm), uv, mat, isl, lod, tint, bake)
        if caps:
            self.face(ring[-1][:-1], mat, lod=lod, dens=dens, trim=trim, tint=tint)
            self.face(ring[0][:-1][::-1], mat, lod=lod, dens=dens, trim=trim, tint=tint)

    # ---- copies that share one baked texture
    def instance(self, build, mats4, bake_at=0, lod=None):
        """build(kit) makes one piece at the origin; mats4 are (R, t) placements."""
        sub = Kit()
        sub.rng, sub.isl, sub.mats, sub._m, sub.trims = self.rng, self.isl, self.mats, self._m, self.trims
        build(sub)
        for i, (R, t) in enumerate(mats4):
            for q in sub.b:
                c = {k: v.copy() for k, v in q.items()}
                c["pos"], c["nrm"] = c["pos"] @ np.asarray(R).T + t, c["nrm"] @ np.asarray(R).T
                c["bake"] = c["bake"] & (i == bake_at)
                c["grp"][:] = self.grp
                if lod is not None:
                    c["lod"][:] = lod
                self.b.append(c)

    def merge(self, other, R=np.eye(3), t=(0, 0, 0)):
        """Take another kit's parts into this one."""
        off = len(self.isl)
        self.isl += other.isl
        remap = np.array([self.mat(m) for m in other.mats])
        for q in other.b:
            c = {k: v.copy() for k, v in q.items()}
            c["pos"], c["nrm"] = c["pos"] @ np.asarray(R).T + np.asarray(t), c["nrm"] @ np.asarray(R).T
            c["isl"] += off
            c["mat"] = remap[c["mat"]]
            self.b.append(c)
        for (x, y, z, *r) in other.lights:
            self.lights.append((*(np.asarray(R) @ np.array([x, y, z]) + np.asarray(t)), *r))

    # ---- walls, windows, doors
    def wall(self, p0, p1, z0, top, mat="stucco", openings=(), reveal=.14, lod=ALL, dens=1.0, base=0.0, tint=(1, 1, 1), back=False):
        """Wall with real openings. top is a height or [(s, z), ...] for gables."""
        f = Frame(p0, p1, base)
        prof = [(0, top), (f.len, top)] if np.isscalar(top) else list(top)
        ring = [(0, z0), (f.len, z0)] + prof[::-1]
        holes = []
        for o in openings:
            s0, s1, a, b = o["s0"], o["s1"], o["z0"], o["z1"]
            holes.append([f.at(s0, a), f.at(s0, b), f.at(s1, b), f.at(s1, a)])
        self.face([f.at(*q) for q in ring], mat, holes=holes, lod=lod if not openings else lod & ~FAR, dens=dens, tint=tint)
        if openings and lod & FAR:
            self.face([f.at(*q) for q in ring], mat, lod=FAR, dens=dens * .25, tint=tint)
        for o in openings:
            s0, s1, a, b = o["s0"], o["s1"], o["z0"], o["z1"]
            d = -o.get("reveal", reveal)
            rl = (lod & ~FAR)
            for q in ([(s0, a, 0), (s1, a, 0), (s1, a, d), (s0, a, d)], [(s0, b, d), (s1, b, d), (s1, b, 0), (s0, b, 0)],
                      [(s0, a, d), (s0, b, d), (s0, b, 0), (s0, a, 0)], [(s1, a, 0), (s1, b, 0), (s1, b, d), (s1, a, d)]):
                self.face([f.at(*t) for t in q], o.get("jamb", mat), lod=rl, dens=dens * .8, tint=tint)
            o["fill"](self, f, s0, s1, a, b, d) if callable(o.get("fill")) else None
            if o.get("sill"):
                self.box(f.at((s0 + s1) / 2, a - .03, .02), (s1 - s0 + .16, .2, .07), f.rot(), o["sill"], skip="", lod=NEAR | MID, dens=dens)
        if back:
            self.face([f.at(s, z, -.2) for s, z in ring][::-1], mat, lod=NEAR, dens=dens * .3)
        return f

    # ---- roofs
    def tile_sheet(self, mat="tile", sp=.235, e=.36, dens=1.9):
        """Reserve one 8 x 8 sheet of baked barrel tiles that every roof tile reuses."""
        self.ts = dict(isl=self.island(dens), sp=sp, e=e, next=0, w=.30, mat=mat)
        r = self.isl[self.ts["isl"]]
        r[:4] = [0, 0, 8 * .30, 8 * e]

    def tiles(self, poly3, bake=False, seg=4, lod=NEAR, eave=True, jitter=1.0):
        """Cover a flat roof facet (3-D polygon) with individual clay barrel tiles."""
        T, rng = self.ts, self.rng
        p = np.asarray(poly3, float)
        n = newell(p)
        n = n if n[2] > 0 else -n
        a = unit(np.cross(Z, n)) if abs(n[2]) < .99999 else np.array([1.0, 0, 0])
        up = np.cross(n, a)
        o = p[0]
        P = Polygon(np.column_stack([(p - o) @ a, (p - o) @ up])).buffer(0)
        x0, y0, x1, y1 = P.bounds
        th = np.linspace(math.pi, 0, seg + 1)
        cs, sn = np.cos(th), np.sin(th)
        pos, nrm, uv, rnds, baked = [], [], [], [], []
        ncol = max(1, int(round((x1 - x0) / T["sp"])))
        sp = (x1 - x0) / ncol
        for k in range(ncol):
            xc = x0 + (k + .5) * sp
            I = P.intersection(LineString([(xc, y0 - 1), (xc, y1 + 1)]))
            shift, colv = int(rng.integers(8)), int(rng.integers(8))
            for g in getattr(I, "geoms", [I]):
                if g.is_empty or g.length < .12:
                    continue
                b0, b1 = sorted((g.coords[0][1], g.coords[-1][1]))
                m = max(1, int(math.ceil((b1 - b0) / T["e"] - .15)))
                in_bake = bake and m >= 10 and T["next"] < 8
                if in_bake:
                    bcol = T["next"]
                    T["next"] += 1
                for j in range(m):
                    ya, yb = b0 + j * T["e"], min(b0 + (j + 1) * T["e"] + .03, b1 + .02)
                    if yb - ya < .06:
                        continue
                    first = in_bake and 1 <= j < 9
                    cv, rv = (bcol, j - 1) if first else (colv, (j + shift) % 8)
                    q = jitter * (0 if first else 1)
                    dx, dz, yaw = rng.normal(0, .006) * q, rng.normal(0, .004) * q, rng.normal(0, .012) * q
                    out = .05 if (j == 0 and eave) else 0
                    ends = []
                    for y, r, h, w in ((ya - out, .092, .026, -1), (yb, .080, .008, 1)):
                        xx = xc + dx + cs * r + yaw * w * .18
                        zz = h + dz + sn * r * .92
                        ends.append(o + np.outer(xx, a) + np.outer(zz, n) + y * up)
                    nn = np.outer(cs, a) + np.outer(sn, n)
                    f = min(1.0, (yb - ya) / T["e"])
                    u = (cv + .08 + .84 * np.arange(seg + 1) / seg) * T["w"]
                    va, vb = (rv + .01) * T["e"], (rv + .01 + .98 * f) * T["e"]
                    for i in range(seg):
                        pos += [[ends[0][i], ends[0][i + 1], ends[1][i + 1]], [ends[0][i], ends[1][i + 1], ends[1][i]]]
                        nrm += [[nn[i], nn[i + 1], nn[i + 1]], [nn[i], nn[i + 1], nn[i]]]
                        uv += [[(u[i], va), (u[i + 1], va), (u[i + 1], vb)], [(u[i], va), (u[i + 1], vb), (u[i], vb)]]
                        rnds += [rv * 8 + cv] * 2
                        baked += [first] * 2
                    if j == 0 and eave:                    # open end of the barrel and the pan beside it
                        c = o + (xc + dx) * a + (.026 + dz) * n + (ya - out) * up
                        self.face([c + a * x * .085 + n * y * .078 for x, y in zip(cs[::-1], sn[::-1])][::-1], "tile_end", trim="tile_end", lod=lod)
                        c = o + (xc + sp / 2) * a
                        ph = np.linspace(math.pi, 2 * math.pi, 4)
                        e0 = [c + a * math.cos(t) * .075 + n * (.052 + math.sin(t) * .062) + up * (ya - .075) for t in ph]
                        e1 = [c + a * math.cos(t) * .07 + n * (.065 + math.sin(t) * .055) + up * (ya + .30) for t in ph]
                        nv = [-(a * math.cos(t) + n * math.sin(t)) for t in ph]
                        for i in range(3):
                            A = np.array([[e0[i], e0[i + 1], e1[i + 1]], [e0[i], e1[i + 1], e1[i]]])
                            uu = np.array([[(0, i * .08), (0, i * .08 + .08), (.37, i * .08 + .08)], [(0, i * .08), (.37, i * .08 + .08), (.37, i * .08)]])
                            i2, f2, _ = self._trim_uv("tile_pan", uu.reshape(-1, 2))
                            self.add(A, np.array([[nv[i], nv[i + 1], nv[i + 1]], [nv[i], nv[i + 1], nv[i]]]), f2.reshape(uu.shape), "tile_pan", i2, lod, bake=False)
        if pos:
            pos, nrm, uv, baked, rnds = map(np.array, (pos, nrm, uv, baked, rnds))
            for flag in (True, False):
                m = baked == flag
                if m.any():
                    self.add(pos[m], nrm[m], uv[m], T["mat"], T["isl"], lod, bake=flag, rnd=rnds[m] / 64.0)

    def ridge(self, a, b, r=.12, lod=NEAR | MID, lift=.05):
        """Row of cap tiles along a ridge or hip, a = lower end."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        L = np.linalg.norm(b - a)
        d = unit(b - a)
        s = unit(np.cross(d, Z))
        t = np.cross(s, d)
        m = max(1, int(round(L / .38)))
        T = self.ts
        th = np.linspace(math.pi, 0, 5)
        P, N, U, R = [], [], [], []
        for j in range(m):
            jit = self.rng.normal(0, .006, 2)
            e = [a + d * (L * (j + w) / m + (.03 if w else -.01)) + t * (lift + h) + s * jit[0] for w, h in ((0, .02), (1, 0))]
            rr = (r * 1.06, r * .92)
            q = [[e[i] + s * math.cos(x) * rr[i] + t * math.sin(x) * rr[i] for x in th] for i in (0, 1)]
            nn = [s * math.cos(x) + t * math.sin(x) for x in th]
            cv, rv = self.rng.integers(8, size=2)
            u = (cv + .08 + .84 * np.arange(5) / 4) * T["w"]
            va, vb = (rv + .01) * T["e"], (rv + .99) * T["e"]
            for i in range(4):
                P += [[q[0][i], q[0][i + 1], q[1][i + 1]], [q[0][i], q[1][i + 1], q[1][i]]]
                N += [[nn[i], nn[i + 1], nn[i + 1]], [nn[i], nn[i + 1], nn[i]]]
                U += [[(u[i], va), (u[i + 1], va), (u[i + 1], vb)], [(u[i], va), (u[i + 1], vb), (u[i], vb)]]
                R += [(rv * 8 + cv) / 64] * 2
            if j == 0:
                self.face([e[0] + s * math.cos(x) * rr[0] + t * math.sin(x) * rr[0] for x in th], "tile_end", trim="tile_end", lod=lod)
        P, N = np.array(P), np.array(N)
        flip = np.einsum("ij,ij->i", np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), N.mean(1)) < 0
        for A in (P, N):
            A[flip] = A[flip][:, [0, 2, 1]]
        U = np.array(U)
        U[flip] = U[flip][:, [0, 2, 1]]
        self.add(P, N, U, T["mat"], T["isl"], lod, bake=False, rnd=np.array(R))

    # ---- output
    def arrays(self):
        return {k: np.concatenate([q[k] for q in self.b]) for k in self.b[0]}

    def pack(self, size=4096, pad=3, tries=14):
        """Skyline packing of all islands; returns atlas coordinates and pixels per metre."""
        I = np.array(self.isl, float)
        used = I[:, 2] > I[:, 0] - 1e8
        wh = np.where(used[:, None], np.maximum(I[:, 2:4] - I[:, 0:2], 0), 0)
        dens = I[:, 4]
        rot = wh[:, 1] > wh[:, 0]                          # lay long pieces flat
        w0, h0 = np.where(rot, wh[:, 1], wh[:, 0]), np.where(rot, wh[:, 0], wh[:, 1])

        def attempt(scale):
            w = np.maximum(np.ceil(w0 * dens * scale), 2) + 2 * pad
            h = np.maximum(np.ceil(h0 * dens * scale), 2) + 2 * pad
            if w.max() > size or (w * h)[used].sum() > size * size:
                return None
            order = np.lexsort((-w, -h))
            sky = [(0, 0, size)]                           # x, y, width
            xy = np.zeros((len(I), 2))
            for i in order:
                if not used[i]:
                    continue
                best = None
                for a in range(len(sky)):
                    x, y, _ = sky[a]
                    if x + w[i] > size:
                        break
                    need, b, yy = w[i], a, y
                    while need > 0:
                        yy = max(yy, sky[b][1])
                        need -= sky[b][2]
                        b += 1
                    if yy + h[i] <= size and (best is None or (yy + h[i], x) < best[:2]):
                        best = (yy + h[i], x, a, yy)
                if best is None:
                    return None
                top, x, a, yy = best
                xy[i] = x, yy
                new, end, b = [(x, top, w[i])], x + w[i], a
                while b < len(sky) and sky[b][0] + sky[b][2] <= end:
                    b += 1
                if b < len(sky) and sky[b][0] < end:
                    sx, sy, sw = sky[b]
                    new.append((end, sy, sx + sw - end))
                    b += 1
                sky[a:b] = new
                k = 0
                while k + 1 < len(sky):
                    if sky[k][1] == sky[k + 1][1]:
                        sky[k] = (sky[k][0], sky[k][1], sky[k][2] + sky[k + 1][2])
                        del sky[k + 1]
                    else:
                        k += 1
            return xy

        lo, hi, good = 1.0, 2.0 * size / math.sqrt(max((wh[:, 0] * wh[:, 1] * dens ** 2)[used].sum(), 1e-6)), None
        for _ in range(tries):
            mid = (lo + hi) / 2
            r = attempt(mid)
            if r is None:
                hi = mid
            else:
                lo, good = mid, (mid, r)
        scale, xy = good if good else (lo, attempt(lo))
        return dict(xy=xy, scale=scale, rot=rot, pad=pad, size=size)

    def atlas_uv(self, A, pk):
        I = np.array(self.isl, float)
        i = A["isl"]
        q = (A["uv"] - I[i, None, 0:2]) * (I[i, 4] * pk["scale"])[:, None, None]
        r = pk["rot"][i]
        h = (I[i, 2] - I[i, 0]) * I[i, 4] * pk["scale"]
        turned = np.stack([q[..., 1], h[:, None] - q[..., 0]], -1)
        q = np.where(r[:, None, None], turned, q)
        return (q + pk["xy"][i][:, None] + pk["pad"]) / pk["size"]


def roof_facets(poly, planes):
    """Split an eaves polygon among its roof planes z = a*x + b*y + c (lowest plane wins)."""
    P = Polygon(poly)
    out = []
    big = 1e3
    for i, (a, b, c) in enumerate(planes):
        g = P
        for j, (a2, b2, c2) in enumerate(planes):
            if i == j:
                continue
            nx, ny, d = a - a2, b - b2, c - c2             # keep where nx*x + ny*y + d <= 0
            L = math.hypot(nx, ny)
            if L < 1e-9:
                continue
            x0, y0 = -d * nx / L ** 2, -d * ny / L ** 2
            ux, uy = -ny / L, nx / L
            half = Polygon([(x0 + ux * big, y0 + uy * big), (x0 - ux * big, y0 - uy * big),
                            (x0 - ux * big - nx / L * big, y0 - uy * big - ny / L * big),
                            (x0 + ux * big - nx / L * big, y0 + uy * big - ny / L * big)])
            g = g.intersection(half)
        for q in (g.geoms if isinstance(g, MultiPolygon) else [g]):
            if q.geom_type == "Polygon" and q.area > .05:
                r = np.array(q.exterior.coords[:-1])
                if Polygon(r).exterior.is_ccw is False:
                    r = r[::-1]
                out.append((i, np.column_stack([r, r @ [a, b] + c])))
    return out


def plane_at(z, e, n, slope, az):
    """Plane through (e, n, z) that falls towards compass direction az with the given slope."""
    a, b = -slope * math.sin(math.radians(az)), -slope * math.cos(math.radians(az))
    return a, b, z - a * e - b * n

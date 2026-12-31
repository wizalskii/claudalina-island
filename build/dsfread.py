"""Read X-Plane DSF scenery files (also 7-zipped ones) without any other tool.

Used to measure the terrain the airport sits on, and by the tests to decode the
finished overlay again.
"""
import struct
import subprocess

import numpy as np

SEVENZIP = r"C:\Program Files\7-Zip\7z.exe"


class DSF:
    def __init__(self, path):
        b = open(path, "rb").read()
        if b[:2] == b"7z":
            b = subprocess.run([SEVENZIP, "e", "-so", str(path)], capture_output=True).stdout
        if b[:8] != b"XPLNEDSF":
            raise ValueError(f"not a DSF: {path}")
        self.b = b
        self.t = {}
        for n, s, e in self._atoms(12, len(b) - 16):
            if n in ("HEAD", "DEFN", "GEOD", "DEMS"):
                for m, s2, e2 in self._atoms(s, e):
                    self.t.setdefault(m, []).append((s2, e2))
            else:
                self.t.setdefault(n, []).append((s, e))
        raw = self.strings("PROP")
        self.props = list(zip(raw[::2], raw[1::2]))
        self.terrains, self.objects = self.strings("TERT"), self.strings("OBJT")
        self.polygons = self.strings("POLY")
        self.pools = [self._pool(*p, np.uint16, 65535.0, *sc)
                      for p, sc in zip(self.t.get("POOL", []), self.t.get("SCAL", []))]
        self.pools32 = [self._pool(*p, np.uint32, 4294967295.0, *sc)
                        for p, sc in zip(self.t.get("PO32", []), self.t.get("SC32", []))]

    def _atoms(self, s, e):
        while s + 8 <= e:
            i, l = struct.unpack_from("<II", self.b, s)
            if l < 8:
                break
            yield struct.pack(">I", i).decode("latin1"), s + 8, s + l
            s += l

    def strings(self, name):
        out = []
        for s, e in self.t.get(name, []):
            out += [x.decode("utf8", "replace") for x in self.b[s:e].split(b"\0")[:-1]]
        return out

    def _pool(self, s, e, dt, top, ss, se):
        b = self.b
        n, planes = struct.unpack_from("<IB", b, s)
        p, size = s + 5, np.dtype(dt).itemsize
        out = np.zeros((n, planes))
        for k in range(planes):
            enc = b[p]
            p += 1
            if enc < 2:
                a = np.frombuffer(b, dt, n, p)
                p += size * n
            else:
                parts, c = [], 0
                while c < n:
                    r = b[p]
                    p += 1
                    m = r & 127
                    if r & 128:
                        parts.append(np.repeat(np.frombuffer(b, dt, 1, p), m))
                        p += size
                    else:
                        parts.append(np.frombuffer(b, dt, m, p))
                        p += size * m
                    c += m
                a = np.concatenate(parts) if parts else np.zeros(0, dt)
            if enc & 1:
                a = np.cumsum(a.astype(np.uint64)).astype(dt)
            scale, off = struct.unpack_from("<ff", b, ss + 8 * k)
            out[:, k] = a.astype(float) * (scale / top if scale else 1.0) + off
        return out

    def commands(self):
        """Yield decoded commands: ('obj', def, pool, i) / ('poly', def, param, windings) / ('tri', def, flags, verts)."""
        b = self.b
        for s, e in self.t.get("CMDS", []):
            p, pool, junc, df, flags = s, 0, 0, 0, 0
            strip = {23: "tri", 24: "tri", 25: "tri", 26: "strip", 27: "strip", 28: "strip",
                     29: "fan", 30: "fan", 31: "fan"}
            while p < e:
                op = b[p]
                p += 1
                if op == 1:
                    pool, = struct.unpack_from("<H", b, p); p += 2
                elif op == 2:
                    junc, = struct.unpack_from("<I", b, p); p += 4
                elif op == 3:
                    df = b[p]; p += 1
                elif op == 4:
                    df, = struct.unpack_from("<H", b, p); p += 2
                elif op == 5:
                    df, = struct.unpack_from("<I", b, p); p += 4
                elif op == 6:
                    p += 1
                elif op == 7:
                    i, = struct.unpack_from("<H", b, p); p += 2
                    yield "obj", df, pool, i
                elif op == 8:
                    a, z = struct.unpack_from("<HH", b, p); p += 4
                    for i in range(a, z):
                        yield "obj", df, pool, i
                elif op == 9:
                    p += 1 + 2 * b[p]
                elif op == 10:
                    p += 4
                elif op == 11:
                    p += 1 + 4 * b[p]
                elif op == 12:
                    prm, n = struct.unpack_from("<HB", b, p); p += 3
                    ix = np.frombuffer(b, "<u2", n, p); p += 2 * n
                    yield "poly", df, prm, [self.pools[pool][ix]]
                elif op == 13:
                    prm, a, z = struct.unpack_from("<HHH", b, p); p += 6
                    yield "poly", df, prm, [self.pools[pool][a:z]]
                elif op == 14:
                    prm, w = struct.unpack_from("<HB", b, p); p += 3
                    ws = []
                    for _ in range(w):
                        n = b[p]; p += 1
                        ws.append(self.pools[pool][np.frombuffer(b, "<u2", n, p)]); p += 2 * n
                    yield "poly", df, prm, ws
                elif op == 15:
                    prm, n = struct.unpack_from("<HB", b, p); p += 3
                    ix = np.frombuffer(b, "<u2", n + 1, p); p += 2 * (n + 1)
                    yield "poly", df, prm, [self.pools[pool][ix[k]:ix[k + 1]] for k in range(n)]
                elif op == 16:
                    pass
                elif op == 17:
                    flags = b[p]; p += 1
                elif op == 18:
                    flags = b[p]; p += 9
                elif op in (23, 26, 29):
                    n = b[p]; p += 1
                    v = self.pools[pool][np.frombuffer(b, "<u2", n, p)]; p += 2 * n
                    yield strip[op], df, flags, v
                elif op in (24, 27, 30):
                    n = b[p]; p += 1
                    ix = np.frombuffer(b, "<u2", 2 * n, p).reshape(-1, 2); p += 4 * n
                    w = min(self.pools[q].shape[1] for q in ix[:, 0])
                    yield strip[op], df, flags, np.array([self.pools[q][i][:w] for q, i in ix])
                elif op in (25, 28, 31):
                    a, z = struct.unpack_from("<HH", b, p); p += 4
                    yield strip[op], df, flags, self.pools[pool][a:z]
                elif op == 32:
                    p += 1 + b[p]
                elif op == 33:
                    p += 2 + struct.unpack_from("<H", b, p)[0]
                elif op == 34:
                    p += 4 + struct.unpack_from("<I", b, p)[0]
                else:
                    raise ValueError(f"unknown DSF command {op} at {p}")

    def elevation_raster(self):
        names = self.strings("DEMN")
        for name, (s, e), (ds, de) in zip(names, self.t.get("DEMI", []), self.t.get("DEMD", [])):
            if name == "elevation":
                _, bpp, fl, w, h, scale, off = struct.unpack_from("<BBHIIff", self.b, s)
                dt = {(0, 4): "<f4", (1, 2): "<i2", (2, 2): "<u2", (1, 1): "i1", (2, 1): "u1", (1, 4): "<i4"}[(fl & 3, bpp)]
                a = np.frombuffer(self.b, dt, w * h, ds).reshape(h, w).astype(float) * (scale or 1) + off
                return a, bool(fl & 4)
        return None, False

    def terrain(self, west, south, east, north):
        """Every terrain triangle touching the box, as (n, 3, 3) lon / lat / elevation."""
        out = []
        for kind, *_r, v in (c for c in self.commands() if c[0] in ("tri", "strip", "fan")):
            v = v[:, :3]
            n = len(v)
            if n < 3 or v[:, 0].max() < west or v[:, 0].min() > east or v[:, 1].max() < south or v[:, 1].min() > north:
                continue
            i = np.arange(n - 2)
            if kind == "tri":
                t = v[: n // 3 * 3].reshape(-1, 3, 3)
            elif kind == "strip":
                t = np.stack([v[i], v[i + 1], v[i + 2]], 1)
            else:
                t = np.stack([np.repeat(v[:1], n - 2, 0), v[i + 1], v[i + 2]], 1)
            m = (t[..., 0].max(1) > west) & (t[..., 0].min(1) < east) & (t[..., 1].max(1) > south) & (t[..., 1].min(1) < north)
            out.append(t[m])
        t = np.concatenate(out)
        d = dict(self.props)
        w0, s0 = float(d["sim/west"]), float(d["sim/south"])
        need = t[..., 2] <= -32767
        if need.any():
            r, post = self.elevation_raster()
            h, w = r.shape
            x = (t[..., 0][need] - w0) * (w - 1 if post else w) - (0 if post else .5)
            y = (t[..., 1][need] - s0) * (h - 1 if post else h) - (0 if post else .5)
            i, j = np.clip(x.astype(int), 0, w - 2), np.clip(y.astype(int), 0, h - 2)
            fx, fy = x - i, y - j
            t[..., 2][need] = (r[j, i] * (1 - fx) + r[j, i + 1] * fx) * (1 - fy) + (r[j + 1, i] * (1 - fx) + r[j + 1, i + 1] * fx) * fy
        return t

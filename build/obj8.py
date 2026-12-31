"""Write and read X-Plane OBJ8 files (x = east, y = up, z = south, clockwise faces)."""
import numpy as np


def write(path, lods, head, tail=(), beyond=0):
    """lods: [(near, far, pos (n,3,3), nrm (n,3,3), uv (n,3,2)), ...] in the modelling frame (x east, y north, z up).
    beyond: the lights in tail stay visible this far, long after the model itself is gone."""
    vt, idx, spans, seen_n = [], [], [], 0
    for near, far, pos, nrm, uv in lods:
        # modelling frame -> X-Plane, and counter-clockwise -> clockwise
        P = np.stack([pos[..., 0], pos[..., 2], -pos[..., 1]], -1)[:, ::-1].reshape(-1, 3)
        N = np.stack([nrm[..., 0], nrm[..., 2], -nrm[..., 1]], -1)[:, ::-1].reshape(-1, 3)
        T = uv[:, ::-1].reshape(-1, 2)
        a = np.column_stack([np.round(P, 4), np.round(N, 3), np.round(T, 6)])
        a[a == 0] = 0.0
        u, inv = np.unique(a, axis=0, return_inverse=True)
        order = np.full(len(u), -1)                         # keep first-use order: kinder to the vertex cache
        first = np.full(len(u), len(inv))
        np.minimum.at(first, inv.ravel(), np.arange(len(inv)))
        rank = np.argsort(first)
        order[rank] = np.arange(len(u))
        vt.append(u[rank])
        spans.append((near, far, sum(len(i) for i in idx), len(inv)))
        idx.append(order[inv.ravel()] + seen_n)
        seen_n += len(u)
    vt, idx = np.concatenate(vt), np.concatenate(idx)
    with open(path, "w", newline="\n") as f:
        f.write("I\n800\nOBJ\n\n" + "\n".join(head) + f"\nPOINT_COUNTS {len(vt)} 0 0 {len(idx)}\n\n")
        f.write("\n".join("VT %.4f %.4f %.4f %.3f %.3f %.3f %.6f %.6f" % tuple(r) for r in vt) + "\n\n")
        k = len(idx) // 10 * 10
        f.write("\n".join("IDX10 " + " ".join(map(str, r)) for r in idx[:k].reshape(-1, 10)) + "\n")
        f.write("\n".join(f"IDX {i}" for i in idx[k:]) + "\n\n")
        for near, far, a, n in spans:
            if len(spans) > 1 or beyond:
                f.write(f"ATTR_LOD {near:g} {far:g}\n")
            f.write(f"TRIS {a} {n}\n")
            if near == 0 and tail:
                f.write("\n".join(tail) + "\n")
        if beyond:
            f.write(f"ATTR_LOD {spans[-1][1]:g} {beyond:g}\n" + "\n".join(tail) + "\n")
    return len(vt), len(idx) // 3


def read(path):
    """Return header lines, vertices (n, 8), and per-LOD triangle indices."""
    head, vt, idx, lods, other, cur = {}, [], [], [], [], None
    for line in open(path):
        w = line.split()
        if not w:
            continue
        if w[0] == "VT":
            vt.append([float(x) for x in w[1:9]])
        elif w[0] in ("IDX", "IDX10"):
            idx += [int(x) for x in w[1:]]
        elif w[0] == "ATTR_LOD":
            cur = (float(w[1]), float(w[2]))
        elif w[0] == "TRIS":
            a, n = int(w[1]), int(w[2])
            lods.append((cur, np.array(idx[a:a + n]).reshape(-1, 3)))
        elif w[0].startswith("LIGHT_"):
            other.append(w)
        else:
            head.setdefault(w[0], []).append(w[1:])
    return head, np.array(vt), lods, other

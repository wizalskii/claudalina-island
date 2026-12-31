"""Buildings must neither float nor sink on the two terrain meshes people use here."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[1]
sys.path[:0] = [str(ROOT / "build"), str(ROOT / "tests")]
import layout  # noqa: E402
from scene import Terrain  # noqa: E402


def main(pack, work):
    bad = []
    for mesh in ("xpme", "stock"):
        t = Terrain(np.load(Path(work) / f"tin_{mesh}.npy"))
        for n, e, no, hdg, up in layout.objects():
            if n not in ("terminal", "tower", "hangar", "workshop", "ne_building", "shed_slope", "tank", "leanto", "shelter", "plant_box", "gate"):
                continue
            v = np.array([ln.split()[1:4] for ln in open(Path(pack) / "objects" / f"{n}.obj") if ln.startswith("VT")], float)
            z0 = t.z(e, no) + up
            low = {}
            for x, y, z in v[v[:, 1] < .3]:             # lowest point of the model at every spot it stands on
                k = (round(x * 2) / 2, round(z * 2) / 2)
                low[k] = min(low.get(k, 9), y)
            foot = [(k, y) for k, y in low.items() if y < -.2]
            g = np.array([t.z(e + k[0], no - k[1]) - z0 for k, _ in foot])
            gap = np.array([y for _, y in foot]) - g    # positive: the foundation ends above the ground
            line = f"{mesh:6}{n:12} ground from {g.min():+.2f} to {g.max():+.2f} m against the floor, foundation reaches {-gap.max():.2f} m or more into it"
            print(line)
            if gap.max() > 0:
                bad.append(f"{mesh}: {n} floats by {gap.max():.2f} m")
            if g.max() > (.45 if mesh == "xpme" else .95) and n in ("terminal", "tower", "hangar", "workshop"):
                bad.append(f"{mesh}: {n} is buried by {g.max():.2f} m")
    print("FAIL\n  " + "\n  ".join(bad) if bad else "PASS: every foundation reaches the ground on both meshes")
    return not bad


if __name__ == "__main__":
    sys.exit(0 if main(*sys.argv[1:3]) else 1)

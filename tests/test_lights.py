"""Compare the runway lights of the finished pack with the FAA's standard layout (AC 150/5340-30, 2.1.2) and with X-Plane's own lights.

    python tests/test_lights.py PACKDIR DSFTOOL.exe WORKDIR XPLANEDIR
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
from shapely.geometry import Point
from shapely.ops import unary_union

sys.path[:0] = [str(Path(__file__).parents[1] / "build"), str(Path(__file__).parent)]
import geo  # noqa: E402
import pavement  # noqa: E402
import site_plan as site  # noqa: E402
from test_dsf import parse  # noqa: E402

FT = .3048


def main(pack, tool, work, xplane):
    pack, bad = Path(pack).resolve(), []
    ok = lambda c, m: None if c else bad.append(m)
    txt = Path(work).resolve() / "lights_check.txt"
    subprocess.run([str(Path(tool).resolve()), "--dsf2text", str(pack / "Earth nav data/+30-120/+33-119.dsf"), str(txt)], check=True, capture_output=True)
    at = {"edge_light": [], "end_light": []}
    for _, f, lon, lat, hdg, *_ in parse(txt.read_text())[0]:
        if Path(f).stem in at:
            s, t = site.st(*geo.ll2en(lat, lon))
            at[Path(f).stem].append((s, t - site.centre(s), t, hdg))
    txt.unlink()
    E, G = (np.array(at[k]) for k in ("edge_light", "end_light"))
    L, HALF = geo.RWY_LEN, pavement.HALF
    # edge lights: facing pairs, evenly spaced, next to the concrete and outside the published width
    a, b = (E[E[:, 1] * q > 0][:, 0] for q in (-1, 1))
    a, b = np.sort(a), np.sort(b)
    ok(len(a) == len(b) and np.abs(a - b).max() < .05, "edge lights are not in facing pairs")
    ends = [G[G[:, 0] < L / 2][:, 0].mean(), G[G[:, 0] > L / 2][:, 0].mean()]
    gap = np.diff(np.r_[ends[0], a, ends[1]])
    ok(np.ptp(gap) < .1 and gap.max() < 61.1, f"spacing {gap.min():.2f} to {gap.max():.2f} m")
    off = np.abs(E[:, 1]) - HALF
    ok(off.min() > 2 * FT - .02 and off.max() < 10 * FT + .02, f"edge lights {off.min():.2f} to {off.max():.2f} m from the concrete")
    ok(np.abs(E[:, 1]).min() > geo.RWY_WID_FT * FT / 2 + 2 * FT - .05, "edge lights inside the published width")
    # end lights: three on each side, 10 ft apart, starting in line with the edge lights, 2 to 10 ft beyond the runway
    for name, m, out in (("04", G[:, 0] < L / 2, -G[:, 0]), ("22", G[:, 0] > L / 2, G[:, 0] - L)):
        for q in (-1, 1):
            t = np.sort(np.abs(G[m & (G[:, 1] * q > 0)][:, 1]))
            ok(len(t) == 3 and np.abs(np.diff(t) - 10 * FT).max() < .03 and abs(t[0] - np.abs(E[:, 1]).mean()) < .05, f"RWY {name}: end lights at {t.round(2)}")
        ok(out[m].min() > 2 * FT and out[m].max() < 10 * FT, f"RWY {name}: end lights {out[m].min():.2f} m beyond the runway")
        away = 1 if name == "04" else -1                     # the green side is the model's south, so its north has to point down the runway
        turn = (G[m][:, 3] - geo.RWY_HDG - (0 if away == 1 else 180) + 180) % 360 - 180
        ok(np.abs(turn).max() < 1, f"RWY {name}: green side turned by {np.abs(turn).max():.0f} degrees")
    new, old = pavement.pads()
    paved = unary_union([site.APRON, *site.CONNECT, *new, old])
    near = min(paved.distance(Point(s, t)) for s, _, t, _ in [*E, *G])
    ok(near > 2 * FT, f"a light stands {near:.2f} m from other pavement")
    # the light each fixture gives: X-Plane's own, and visible far away
    known = {w[1] for w in (ln.split() for ln in open(Path(xplane) / "Resources/bitmaps/world/lites/lights.txt", errors="replace")) if len(w) > 9}
    for n, want in (("edge_light", ["edge_mirl_omni_w"]), ("end_light", ["thresh_mirl_g", "thresh_mirl_r_rev"])):
        lod, seen = None, {}
        for w in (ln.split() for ln in open(pack / f"objects/{n}.obj")):
            if w and w[0] == "ATTR_LOD":
                lod = float(w[2])
            elif w and w[0] == "LIGHT_NAMED":
                seen.setdefault(lod, []).append(w[1])
                ok(w[1] in known, f"{n}: X-Plane has no light {w[1]}")
        ok(len(seen) == 2 and all(v == want for v in seen.values()) and max(k or 0 for k in seen) >= 20000, f"{n}: lights {seen}")
    print(f"{len(E)} edge lights in {len(a)} pairs, {gap.mean() / FT:.1f} ft apart, {off.mean() / FT:.1f} ft from the concrete; {len(G)} end lights; nearest other pavement {near:.1f} m")
    print("\n".join("FAIL: " + b for b in bad) or "PASS: runway lights follow the standard layout")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main(*sys.argv[1:5])

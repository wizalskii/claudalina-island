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


def beams(path):
    """The lights of the slope unit per distance range: tilt of the steady light, and (color, direction, cosine, dark spans) of the beams."""
    sets, lod, dark, tilt = {}, None, [], 0
    for w in (ln.split() for ln in open(path)):
        if not w:
            continue
        if w[0] == "ATTR_LOD":
            lod = float(w[2])
        elif w[0] == "ANIM_begin":
            dark, tilt = [], 0
        elif w[0] == "ANIM_rotate":
            tilt = -float(w[4])
        elif w[0] == "ANIM_hide":
            dark.append((float(w[1]), float(w[2])))
        elif w[:2] == ["LIGHT_NAMED", "VASI"]:
            sets.setdefault(lod, [[], []])[0].append(tilt)
        elif w[0] == "LIGHT_PARAM":
            r, g, _ = map(float, w[5:8])
            sets.setdefault(lod, [[], []])[1].append(("red" if r > 4 * g else "white", np.array(w[9:12], float), float(w[12]), tuple(dark)))
    return sets


def signal(unit, view):
    """What an aircraft sees in direction view (x, y, z of the model): steady color, pulse colors and pulses per second."""
    view = view / np.linalg.norm(view)
    tilt, = unit[0]
    steady = "white" if np.degrees(np.arcsin(view[1])) > tilt else "red"
    seen = [(c, d) for c, v, w, d in unit[1] if v @ view > w]
    clock = np.arange(0, 1, .01) + .005
    lit = np.array([any(not any(a <= t < b for a, b in d) for _, d in seen) for t in clock])
    return steady, {c for c, _ in seen}, int((lit & ~np.roll(lit, 1)).sum())


def main(pack, tool, work, xplane):
    pack, bad = Path(pack).resolve(), []
    ok = lambda c, m: None if c else bad.append(m)
    txt = Path(work).resolve() / "lights_check.txt"
    subprocess.run([str(Path(tool).resolve()), "--dsf2text", str(pack / "Earth nav data/+30-120/+33-119.dsf"), str(txt)], check=True, capture_output=True)
    at = {"edge_light": [], "end_light": [], "slope_unit": [], "prop_a": []}
    for _, f, lon, lat, hdg, *_ in parse(txt.read_text())[0]:
        if Path(f).stem in at:
            s, t = site.st(*geo.ll2en(lat, lon))
            at[Path(f).stem].append((s, t - site.centre(s), t, hdg) if Path(f).stem.endswith("light") else (s, t, hdg))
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
    # slope light: one unit left of RWY 22, and its signal all the way down a straight approach (AIM 2-1-2)
    (us, ut, uh), = at["slope_unit"]
    ok(100 < L - us < 250 and 15 < ut - site.centre(us) < 45, f"slope light at s {us:.0f}, t {ut:.0f}")
    ok(abs((uh - geo.RWY_HDG - 180 + 180) % 360 - 180) < .1, f"slope light turned to {uh:.1f}")
    units = beams(pack / "objects/slope_unit.obj")
    ok(len(units) == 2 and max(units) >= 20000 and all(u[0] == [2.8] for u in units.values()), f"slope light: ranges {list(units)}")
    want = {.5: ("red", {"red"}, 2), 1.2: ("red", {"red"}, 2), 1.9: ("red", {"red"}, 1), 2.3: ("red", {"red"}, 1), 2.6: ("red", set(), 0), 2.75: ("red", set(), 0),
            2.85: ("white", set(), 0), 3.0: ("white", set(), 0), 3.15: ("white", set(), 0), 3.5: ("white", {"white"}, 1), 4.0: ("white", {"white"}, 1), 5: ("white", {"white"}, 2), 9: ("white", {"white"}, 2)}
    for u in units.values():
        for far in (60, 150, 400, 1000, 3000, 7400):      # meters before the threshold, on the extended center line
            along, side = L + far - us, ut - site.centre(L)       # the model's front looks up the approach, its +x is toward the runway
            for deg, w in want.items():
                got = signal(u, np.array([side, np.hypot(along, side) * np.tan(np.radians(deg)), along]))
                ok(got == w, f"slope light {far} m out at {deg} degrees: {got}, expected {w}")
    # parked aircraft: light ones, and nobody starts a flight inside one
    ga = at["prop_a"]
    ok(len(ga) == 3, f"{len(ga)} parked aircraft")
    ramp = [site.st(*geo.ll2en(float(w[1]), float(w[2]))) for w in (ln.split() for ln in open(pack / "Earth nav data/apt.dat", encoding="utf8")) if w and w[0] == "1300"]
    free = min(np.hypot(a - s, b - t) for a, b in ramp for s, t, _ in ga)
    ok(free > 12, f"a ramp start is {free:.1f} m from a parked aircraft")
    print(f"slope light checked at {len(want)} angles; {len(ga)} parked aircraft, nearest ramp start {free:.1f} m")
    print(f"{len(E)} edge lights in {len(a)} pairs, {gap.mean() / FT:.1f} ft apart, {off.mean() / FT:.1f} ft from the concrete; {len(G)} end lights; nearest other pavement {near:.1f} m")
    print("\n".join("FAIL: " + b for b in bad) or "PASS: runway lights follow the standard layout")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main(*sys.argv[1:5])

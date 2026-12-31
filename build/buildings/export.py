"""Write the finished models as X-Plane objects with three levels of detail and night lights.

    python build/buildings/export.py NAME WORKDIR OUTDIR
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import obj8

LODS = {"terminal": (0, 260, 900, 7000), "tower": (0, 260, 900, 9000), "hangar": (0, 300, 1100, 9000)}
ANCHORS = {"terminal": (77.0, -203.0), "tower": (77.0, -203.0), "hangar": (75.5, -311.5)}
SMALL = {"fence": 350, "fence_end": 250, "rocks": 260, "marker": 3500, "edge_light": 500, "end_light": 500, "picnic": 350, "tiedown": 120, "slope_unit": 1200}
# X-Plane's own medium-intensity runway lights, in the lens (0.39 m up); "front" is south as modelled, "_rev" is north
RUNWAY = {"edge_light": ["LIGHT_NAMED edge_mirl_omni_w 0 0.39 0"], "end_light": ["LIGHT_NAMED thresh_mirl_g 0 0.39 0", "LIGHT_NAMED thresh_mirl_r_rev 0 0.39 0"]}


def slope(at=(.45, .63, .36), cone=.997):
    """The pulsating slope light, for a 3.00 degree path. X-Plane has none, so it is put together from lights that it has.

    Its own slope light, tilted to 2.80 degrees, gives the steady part: white above, red below. Narrow beams, switched off and on by the
    clock, add the pulses: white from 3.20 degrees up, red from 2.55 down, and twice as many of them beyond 4.20 and 1.60 (FAA AIM 2-1-2:
    the pulsating rate increases further away from the path). Between two beams the edge
    moves by up to 0.2 degrees. In candela lights the last number is the cosine of the beam's half angle."""
    p = "%g %g %g" % at
    out = ["ANIM_begin", f"ANIM_trans {p} {p} 0 0 none", "ANIM_rotate 1 0 0 -2.8 -2.8 0 0 none", "LIGHT_NAMED VASI 0 0 0", "ANIM_end"]
    half, clock = math.degrees(math.acos(cone)), "sim/time/total_running_time_sec"
    white, red, one, two = "1 1 1 250000cd", "4.37 0.1 0.04 60000cd", [(.4, 1)], [(0, .5), (.9, 1)]
    for color, start, up, dark in ((white, 3.20, 1, one), (white, 4.20, 1, two), (red, 2.55, -1, one), (red, 1.60, -1, two)):
        out.append("ANIM_begin")
        for a, b in dark:
            out += [f"ANIM_hide {a} {b} {clock}", "ANIM_keyframe_loop 1"]
        beams = [(start + up * half, az, cone) for az in np.arange(-7.5, 12.6, 2.5)]      # side by side, more of them toward the runway
        if up > 0:
            beams.append((start + .8 + 25.84, 2.5, .9))      # and a broad one for very steep approaches
        for el, az, w in beams:
            e, a = math.radians(el), math.radians(az)
            out.append(f"LIGHT_PARAM spot_params_bb_day_pm {p} {color} {math.cos(e) * math.sin(a):.6f} {math.sin(e):.6f} {math.cos(e) * math.cos(a):.6f} {w:g}")
        out.append("ANIM_end")
    return out


RUNWAY["slope_unit"] = slope()
NIGHT = 84                                              # nits of a fully white night texel (compose.py stores them 1.8 x brighter)


def lights(rows, anchor):
    out = []
    for x, y, z, w, c, kind in rows:
        p = "%.3f %.3f %.3f" % (x - anchor[0], z, -(y - anchor[1]))
        c = "%.2f %.2f %.2f" % tuple(c)
        if kind == "lamp":
            out += [f"LIGHT_PARAM spot_params_sp_pm {p} {c} 1 {w * 9:g} 0 -1 0 0", f"LIGHT_PARAM spot_params_bb_pm {p} {c} {w * 5:g} 0 -1 0 1"]
        elif kind == "ceiling":
            out += [f"LIGHT_PARAM spot_params_sp_pm {p} {c} 1 {w * 11:g} 0 -1 0 0.1"]
        elif kind == "flood":
            out += [f"LIGHT_PARAM spot_params_sp_pm {p} {c} 1 {w * 26:g} 0 -0.88 -0.47 0.35", f"LIGHT_PARAM spot_params_bb_pm {p} {c} {w * 12:g} 0 -0.6 -0.8 0.6"]
        elif kind == "bay":
            out += [f"LIGHT_PARAM spot_params_sp_pm {p} {c} 1 {w * 5:g} 0 -1 0 0.1"]
    return out


def save(path, tex, A, sel, lod, anchor, tail=(), beyond=0):
    o = np.array([anchor[0], anchor[1], 0.0])
    parts = []
    for i, bit in enumerate((1, 2, 4)):
        if i + 1 >= len(lod):
            break
        m = sel & ((A["lod"] & bit) > 0)
        if m.any():
            parts.append((lod[i], lod[i + 1], A["pos"][m] - o, A["nrm"][m], A["auv"][m]))
    head = [f"TEXTURE {tex}.dds", f"TEXTURE_LIT {tex}_LIT.dds", f"TEXTURE_NORMAL {tex}_NML.png", "NORMAL_METALNESS", "GLOBAL_specular 1.0", f"GLOBAL_luminance {NIGHT}"]
    v, t = obj8.write(path, parts, head, tail, beyond)
    print(f"{path.name}: {v} vertices, {t} triangles, lods {[(int(a), int(b), len(p)) for a, b, p, _, _ in parts]}, lights {sum('LIGHT_' in x for x in tail)}, {path.stat().st_size // 1024} KB")


def main(name, work, out):
    work, out = Path(work), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    D = np.load(work / f"{name}.npz", allow_pickle=True)
    A = {k: D[k] for k in ("pos", "nrm", "auv", "lod", "export", "grp")}
    groups = json.loads(str(D["groups"]))
    L = [tuple(r) for r in D["lights"]]
    if not groups:
        save(out / f"{name}.obj", name, A, A["export"], LODS[name], ANCHORS[name], lights(L, ANCHORS[name]))
        return
    for i, (g, at) in enumerate(groups.items(), 1):
        lod = (0, SMALL[g]) if g in SMALL else (0, 250, 900, 6000)
        if g in ("marker",):
            lod = (0, 400, 1500, 4000)
        save(out / f"{g}.obj", name, A, A["export"] & (A["grp"] == i), lod, at, RUNWAY.get(g, ()), 50000 if g in RUNWAY else 0)


if __name__ == "__main__":
    main(*sys.argv[1:4])

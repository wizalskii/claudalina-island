"""Compare the finished apt.dat with the figures the FAA publishes, using only the file itself."""
import math
import re
import sys
from pathlib import Path

from pyproj import Geod
from shapely.geometry import Point, Polygon

# as printed by the FAA: degrees-minutes, feet
FAA = {"04": ("33-24.157333N", "118-25.187167W"), "22": ("33-24.442333N", "118-24.705167W")}
LENGTH_FT, WIDTH_FT, TRUE, ELEVATION = 3000, 75, 55, 1602


def deg(t):
    d, m, h = re.match(r"(\d+)-([\d.]+)([NSEW])", t).groups()
    return (int(d) + float(m) / 60) * (-1 if h in "SW" else 1)


def main(pack):
    rows = [ln.split() for ln in (Path(pack) / "Earth nav data" / "apt.dat").read_text().splitlines()]
    by = lambda c: [r for r in rows if r and r[0] == str(c)]
    g, bad = Geod(ellps="GRS80"), []
    ok = lambda c, t: bad.append(t) if not c else None
    r, = by(100)
    ends = {r[8]: (float(r[9]), float(r[10])), r[17]: (float(r[18]), float(r[19]))}
    ok(len(r) == 26, f"row 100 has {len(r)} fields, not 26")
    for k, (la, lo) in FAA.items():
        d = g.inv(lo_ := deg(lo), la_ := deg(la), ends[k][1], ends[k][0])[2] / .3048
        ok(d < 1, f"runway end {k} is {d:.2f} ft off")
    az, _, m = g.inv(ends["04"][1], ends["04"][0], ends["22"][1], ends["22"][0])
    ft = m / .3048
    ok(abs(ft - LENGTH_FT) < 1, f"length {ft:.1f} ft")
    ok(abs(az % 360 - TRUE) < .5, f"heading {az:.2f}")   # the FAA prints whole degrees
    ok(abs(float(r[1]) / .3048 - WIDTH_FT) < .1, "width")
    ok(by(1)[0][1] == str(ELEVATION) and by(1)[0][4] == "KAVX", "airport row")
    ok({(x[0], x[1]) for c in (1050, 1051, 1055, 1056) for x in by(c)} == {("1050", "120675"), ("1051", "122700"), ("1055", "127400"), ("1056", "127400")}, "radio frequencies")
    ok(not any(x[1] == "flatten" for x in by(1302)), "terrain must not be flattened")
    ok(not by(1054) and not by(18), "no tower service and no beacon at KAVX")
    p, = by(21)                                           # slope lights: two-light PAPI, 3 degrees, seen by traffic landing on 22
    to, _, d = g.inv(ends["22"][1], ends["22"][0], float(p[2]), float(p[1]))
    turn = (to - float(p[4]) + 180) % 360 - 180           # negative: left of the landing direction
    ok(p[3] == "7" and p[5] == "3.00" and len(p) == 6, "slope lights: type or angle")
    ok(abs((float(p[4]) - (TRUE + 180) + 180) % 360 - 180) < .5, f"slope lights face {p[4]}")
    ok(-15 < turn < -4 and 100 < d < 250, f"slope lights at {d:.0f} m, {turn:.1f} degrees")
    signs = by(20)                                        # distance signs: right of traffic landing on 22, 50 ft or more off the runway
    ok(len(signs) == 2 and all(x[5] == "4" for x in signs), "two large distance signs")
    for x in signs:
        to, _, d = g.inv(ends["04"][1], ends["04"][0], float(x[2]), float(x[1]))
        along, side = d * math.cos(math.radians(to - TRUE)), d * math.sin(math.radians(to - TRUE))
        want = "{@B}%d{@@}%d" % (round(along / 304.8), round((914.4 - along) / 304.8))
        ok(x[6] == want and abs(along - 304.8 * round(along / 304.8)) < 15.3, f"distance sign {x[6]} at {along / .3048:.0f} ft, expected {want}")
        ok(-34.3 < side < -26.6 and abs((float(x[3]) - (TRUE + 180) + 180) % 360 - 180) < .5, f"distance sign {side:.1f} m to the side, facing {x[3]}")
    ok({(x[1], x[2]) for x in by(1101)} == {("04", "left"), ("22", "right")}, "traffic pattern")
    # polygons: closed, simple, outlines anticlockwise and holes clockwise
    poly, cur, kind = [], [], None
    for x in rows:
        if x and x[0] in ("110", "130"):
            kind, first = x[0], True
        elif x and x[0] in ("111", "113"):
            cur.append((float(x[2]), float(x[1])))
            if x[0] == "113":
                p = Polygon(cur)
                ok(p.is_valid, f"{kind} crosses itself")
                ok(p.exterior.is_ccw == first, f"{kind} runs the wrong way round")
                poly.append((kind, first, p))
                cur, first = [], False
    ok(not cur, "an outline is not closed")
    apron = max((p for k, f, p in poly if k == "110" and f), key=lambda p: p.area)
    bound, = [p for k, f, p in poly if k == "130" and f]
    on = [apron.contains(Point(float(x[2]), float(x[1]))) for x in by(1300)]
    ok(all(on), f"{on.count(False)} stands are off the apron")
    ok(len(by(1300)) == len(by(1301)), "stand details missing")
    ok(all(bound.contains(Point(b, a)) for a, b in ends.values()), "runway outside the boundary")
    # taxi network: every node reachable
    nodes = {int(x[4]) for x in by(1201)}
    edges = [(int(x[1]), int(x[2])) for x in by(1202)]
    seen, todo = {0}, [0]
    while todo:
        a = todo.pop()
        for p, q in edges:
            for u, v in ((p, q), (q, p)):
                if u == a and v not in seen:
                    seen.add(v), todo.append(v)
    ok(seen == nodes, f"taxi nodes cut off: {nodes - seen}")
    print(f"runway {ft:.1f} ft at {az:.2f} degrees true; {len(poly)} outlines, {len(on)} stands, {len(nodes)} taxi nodes, {len(edges)} edges")
    print("FAIL\n  " + "\n  ".join(bad) if bad else "PASS: apt.dat matches the FAA figures")
    return not bad


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1]) else 1)

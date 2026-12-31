"""Write the airport data file from FAA figures and the measured layout.

    python build/apt.py PACKDIR

Nothing here is copied from X-Plane's stock KAVX. Runway surface 15 is transparent, so the painted
concrete shows; the numbers of the runway itself are the FAA's.
"""
import sys
from pathlib import Path

from shapely.geometry import Polygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

import geo
import layout
import pavement as pv
import site_plan as site

FAA = "effective 24 December 2026"
ELEVATION = 1602
META = {"city": "Avalon", "country": "USA United States", "datum_lat": f"{geo.ARP_LAT:.7f}", "datum_lon": f"{geo.ARP_LON:.7f}", "faa_code": "AVX", "gui_label": "3D",
        "iata_code": "AVX", "icao_code": "KAVX", "region_code": "K2", "state": "California", "transition_alt": "18000"}
RADIO = [(1050, 120675, "ASOS"), (1051, 122700, "CTAF"), (1055, 127400, "SOCAL APP"), (1056, 127400, "SOCAL DEP")]
TOWER = (84.7, -202.0, 36)                              # E, N, eye height in feet: the old tower cab


def ll(s, t):
    return "{:.8f} {:.8f}".format(*geo.en2ll(*site.en(s, t)))


def rings(poly, tol=.3):
    """apt.dat node rows of a polygon: outline anticlockwise, holes clockwise."""
    out = []
    for q in getattr(poly, "geoms", [poly]):
        q = q.simplify(tol)
        q = orient(Polygon([site.en(*p) for p in q.exterior.coords], [[site.en(*p) for p in h.coords] for h in q.interiors]))
        for r in (q.exterior, *q.interiors):
            c = [geo.en2ll(*p) for p in r.coords[:-1]]
            out += [f"{113 if i == len(c) - 1 else 111} {la:.8f} {lo:.8f}" for i, (la, lo) in enumerate(c)]
    return out


def taxi():
    """Taxi network in runway axes: nodes, and edges (a, b, kind, on the runway side of the hold line)."""
    line = lambda s: 36.42 + (s + 17.3) * .00114         # painted taxiway centre line
    c = site.centre
    N = {"A0": (-26.5, line(-26.5)), "A1": (281, line(281)), "A2": (503, line(503)), "A3": (934, line(934)),
         "H0": (-26.5, 33.0), "H1": (281, 33.6), "H2": (503, 33.6), "H3": (934, 31.4),
         "P0": (-26.5, 5), "Q0": (-15, c(-15)), "P3": (933, 7), "Q3": (924, c(924)),
         "R0": (0, c(0)), "R1": (281, c(281)), "R2": (503, c(503)), "R3": (geo.RWY_LEN, c(914)),
         "W1": (291, 50), "W2": (303, 76), "W3": (318, 106), "W4": (333, 131), "E1": (489, 54), "E2": (482, 76), "E3": (470, 104), "E4": (456, 128)}
    row = [352, 366, 380, 394, 407, 421, 434]
    N |= {f"L{i}": (s, 151.5) for i, s in enumerate(row)}
    chain = lambda *k: list(zip(k, k[1:]))
    E = [(a, b, "taxiway_B", False) for a, b in [*chain("A0", "A1", "A2", "A3"), ("A0", "H0"), ("A1", "H1"), ("A2", "H2"), ("A3", "H3"),
                                                 *chain("A1", "W1", "W2", "W3", "W4", *(f"L{i}" for i in range(7)), "E4", "E3", "E2", "E1", "A2")]]
    E += [(a, b, "taxiway_B", True) for a, b in [*chain("H0", "P0", "Q0", "R0"), ("H1", "R1"), ("H2", "R2"), *chain("H3", "P3", "Q3", "R3")]]
    E += [(a, b, "runway", True) for a, b in chain("R0", "R1", "R2", "R3")]
    return N, E


def text():
    t = ["I", f"1200 Claudalina Island scenery, built from FAA airport data ({FAA})", "", f"1 {ELEVATION} 0 0 KAVX Catalina Airport in the Sky"]
    t += [f"1302 {k} {v}" for k, v in META.items()]
    (a, b), (c, d) = geo.RWY04, geo.RWY22
    # width, transparent surface, no shoulder, smoothness, no centre lights, no edge lights, no distance signs; markings are painted
    t.append(f"100 {geo.RWY_WID_FT * geo.FT:.2f} 15 0 0.25 0 0 0 04 {a:.8f} {b:.8f} 0.00 0.00 0 0 0 0 22 {c:.8f} {d:.8f} 0.00 0.00 0 0 0 2")
    new, old = pv.pads()
    for name, g in (("Taxiway and apron", unary_union([site.APRON, *site.CONNECT])), ("Turn pads", unary_union([*new, *(old if isinstance(old, (list, tuple)) else [old])])),
                    ("Parking and road", unary_union([site.LOT, site.ROAD, site.DRIVE]))):
        for q in getattr(g, "geoms", [g]):
            if q.area > 5:
                t += ["", f"110 15 0.25 0.00 {name}", *rings(q)]
    t += ["", "130 Airport boundary", *rings(Polygon(site.PLATEAU.buffer(6).exterior), 2)]
    t.append("\n14 {:.8f} {:.8f} {} 0 Old tower".format(*geo.en2ll(*TOWER[:2]), TOWER[2]))
    # the real unit is a pulsating single light, which X-Plane does not have; type 7 is a two-light PAPI on the left
    t.append("21 {:.8f} {:.8f} 7 {:.2f} 3.00".format(*geo.en2ll(*layout.SLOPE), geo.RWY_HDG + 180))
    for s, q, front, back in layout.SIGNS:               # X-Plane's own large distance signs; the front is read when landing on 22
        t.append("20 {:.8f} {:.8f} {:.2f} 0 4 {{@B}}{}{{@@}}{}".format(*geo.en2ll(*site.en(s, q)), geo.RWY_HDG + 180, front, back))
    t.append("19 {:.8f} {:.8f} 1 Windsock".format(*geo.en2ll(*layout.CIRCLE)))
    nose = (geo.RWY_HDG - 90) % 360                      # noses towards the runway
    for i, (s, q) in enumerate(layout.STANDS, 1):
        t += [f"1300 {ll(s, q)} {nose:.2f} tie_down turboprops|props|helos Tie-down {i}", "1301 A general_aviation"]
    t.append("")
    for rwy, winds, side in ((22, ("145 325 999", "000 360 5"), "right"), (4, ("325 145 999",), "left")):
        t += [f"1000 Runway {rwy:02d}", *(f"1001 KAVX {w}" for w in winds), "1002 KAVX 0", "1003 KAVX 0.0", "1004 0000 2400"]
        t += [f"1110 {rwy:02d} 122700 arrivals|departures turboprops|props|helos 000360 000360 Runway {rwy:02d}", f"1101 {rwy:02d} {side}"]
    N, E = taxi()
    k = {n: i for i, n in enumerate(N)}
    t += ["", "1200 Taxi routes", *(f"1201 {ll(*p)} both {k[n]} {n}" for n, p in N.items())]
    for a, b, kind, hot in E:
        t.append(f"1202 {k[a]} {k[b]} twoway {kind}" + (" 04/22" if kind == "runway" else ""))
        if hot and kind != "runway":
            t += ["1204 departure 04,22", "1204 arrival 04,22"]
    t += ["", *(f"{r} {f} {n}" for r, f, n in RADIO), "", "99"]
    return "\n".join(t) + "\n"


def main(pack):
    f = Path(pack) / "Earth nav data" / "apt.dat"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(text(), newline="\n")
    print(f"{f.name}: {len(f.read_text().splitlines())} rows")


if __name__ == "__main__":
    main(sys.argv[1])

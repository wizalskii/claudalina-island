"""Where everything stands. E and N in meters (see geo.py); headings in degrees, 0 = as modelled; height above the ground."""
import math

import site_plan as site
from geo import RWY_HDG

# name, E, N, height of the model's zero level above the ground
_B = [("terminal", 77, -203, .15), ("tower", 77, -203, .15), ("hangar", 75.5, -311.5, .15), ("workshop", 99.23, -334.81, .12),
      ("ne_building", 159.62, -123.58, .55), ("shed_slope", 125.87, -161.80, .20), ("plant_box", 100.19, -187.99, 0),
      ("leanto", 87.9, -332.0, 0), ("tank", 50.7, -333.8, .30), ("shelter", -240.98, 232.37, 0), ("flagpole", 68.8, -220.4, 0),
      ("utility_pole", 92.2, -311.4, 0), ("gate", 52.5, -183.0, 0)]
BUILDINGS = [(n, e, no) for n, e, no, _ in _B]

CIRCLE = (81.1, 184.9)                                  # segmented circle with the windsock in its middle
_MARKERS = [(75.9, 202.4), (84.2, 202.8), (90.6, 201.0), (95.6, 196.1), (98.9, 189.5), (99.1, 182.1), (96.4, 175.6), (92.6, 170.7), (86.1, 167.9),
            (78.9, 167.0), (72.7, 169.2), (67.2, 174.0), (64.0, 180.0), (63.1, 186.8), (64.7, 192.8), (69.5, 198.8)]
STANDS = [(352, 134), (366, 134), (381, 133), (395, 134), (405, 133), (420, 134), (438, 139),
          (350, 168), (364, 169), (380, 169), (394, 170), (407, 171), (421, 170), (434, 169)]      # (s, t), noses toward the runway
SLOPE = (273.6, 163.4)                                  # pulsating slope light left of RWY 22, found in the lidar scan; its signal is in export.py
GA = "lib/airport/aircraft/general_aviation/prop_a.obj"  # X-Plane's own parked light aircraft: Cessna 172, Piper PA-28 or Beech Baron
PARKED = [(394, 170), (421, 170)]                       # stands taken by parked aircraft
BY_HANGAR = (91.0, -283.0, 318)                         # E, N, heading of the one in front of the hangar
SIGNS = [(606.6, -27.3, 2, 1), (301.6, -27.0, 1, 2)]    # distance signs, in apt.dat: s and t from lidar, number for RWY 22 traffic, for RWY 04
_RAMP = [[(372.6, 179.6), (331.4, 176.4)], [(403.5, 180.8), (436, 181.2)]]          # post and rail fence between the ramp and the car park
_FENCE = [(388, 237), (381, 243), (377.5, 252), (376, 262), (378, 280), (380, 295)]
# Runway lights by FAA AC 150/5340-30, 2.1.2 (the real runway has none left to copy): 2 to 10 ft off the pavement, which holds here for
# the 60 ft of concrete and for the published 75 ft; end lights 3 ft beyond the runway, outside the paved overruns, 10 ft apart.
LIGHTS, ENDS, STEP = 12.1, (-.9, 915.23), 3.048


def _along(path, step):
    """Points every step meters along a line of (E, N) points, with the direction as a compass bearing."""
    out, left = [], step / 2
    for (x0, y0), (x1, y1) in zip(path, path[1:]):
        d = math.hypot(x1 - x0, y1 - y0)
        b = math.degrees(math.atan2(x1 - x0, y1 - y0))
        while left <= d:
            out.append((x0 + (x1 - x0) * left / d, y0 + (y1 - y0) * left / d, b))
            left += step
        left -= d
    return out


def objects():
    """Every object of the pack: (name, E, N, heading, height above ground)."""
    o = [(n, e, no, 0, h) for n, e, no, h in _B]
    for e, n in _MARKERS:                               # long side along the circle
        o.append(("marker", e, n, math.degrees(math.atan2(e - CIRCLE[0], n - CIRCLE[1])), 0))
    for path in (_FENCE, *_RAMP):
        f = [site.en(*p) for p in path]
        o += [("fence", e, n, b - 90, 0) for e, n, b in _along(f, 2.4)]
        o.append(("fence_end", *f[-1], 0, 0))
    o += [("rocks", e, n, b - 90, 0) for e, n, b in _along([site.en(*p) for p in site.OVAL.exterior.coords], 2.2)]
    for i in range(1, 15):                              # edge lights in pairs every 200 ft, clear of both turn-offs
        s = ENDS[0] + i * (ENDS[1] - ENDS[0]) / 15
        o += [("edge_light", *site.en(s, site.centre(s) + side * LIGHTS), RWY_HDG, 0) for side in (-1, 1)]
    for s, turn in zip(ENDS, (0, 180)):                 # green side toward landing aircraft
        o += [("end_light", *site.en(s, site.centre(s) + side * (LIGHTS + k * STEP)), RWY_HDG + turn, 0) for side in (-1, 1) for k in range(3)]
    for s, t in STANDS:                                 # two wing rings and a tail ring
        o += [("tiedown", *site.en(s + a, t + b), RWY_HDG, 0) for a, b in ((-3, 0), (3, 0), (0, 5))]
    o.append(("slope_unit", *SLOPE, RWY_HDG + 180, 0))
    o += [(GA, *site.en(*p), RWY_HDG - 90, 0) for p in PARKED] + [(GA, *BY_HANGAR, 0)]
    o.append(("picnic", -240.98, 232.37, 38, 0))
    return [(n, e, no, h % 360, z) for n, e, no, h, z in o]

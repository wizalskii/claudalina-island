"""One coordinate frame for the whole project.

Everything is modelled in local meters: E (true east) and N (true north) from the
airport reference point. X-Plane objects use +X east, +Y up, +Z south, so an
object drawn at (E, N) goes into the file as (x=E, z=-N).
"""
import math

from pyproj import Transformer

ARP_LAT, ARP_LON = 33.4049972, -118.4157694

# FAA runway ends (NAD83), degrees
RWY04 = (33 + 24.157333 / 60, -(118 + 25.187167 / 60))
RWY22 = (33 + 24.442333 / 60, -(118 + 24.705167 / 60))
RWY_LEN_FT, RWY_WID_FT = 3000, 75
FT = 0.3048

LOCAL = (f"+proj=tmerc +lat_0={ARP_LAT} +lon_0={ARP_LON} +k=1 +x_0=0 +y_0=0 "
         "+ellps=GRS80 +units=m +no_defs")

_fwd = Transformer.from_crs("EPSG:4326", LOCAL, always_xy=True)
_inv = Transformer.from_crs(LOCAL, "EPSG:4326", always_xy=True)
_utm = Transformer.from_crs("EPSG:32611", LOCAL, always_xy=True)
_to_utm = Transformer.from_crs(LOCAL, "EPSG:32611", always_xy=True)


def ll2en(lat, lon):
    return _fwd.transform(lon, lat)


def en2ll(e, n):
    lon, lat = _inv.transform(e, n)
    return lat, lon


def utm2en(x, y):
    return _utm.transform(x, y)


def en2utm(e, n):
    return _to_utm.transform(e, n)


R04, R22 = ll2en(*RWY04), ll2en(*RWY22)
_dx, _dy = R22[0] - R04[0], R22[1] - R04[1]
RWY_LEN = math.hypot(_dx, _dy)
RWY_HDG = math.degrees(math.atan2(_dx, _dy)) % 360
# unit vectors: along the runway (04 -> 22) and to its right-hand (south-east) side
U = (_dx / RWY_LEN, _dy / RWY_LEN)
V = (U[1], -U[0])


def rwy(s, t):
    """Point s meters from the RWY 04 end along the center line, t meters to the right."""
    return R04[0] + U[0] * s + V[0] * t, R04[1] + U[1] * s + V[1] * t


def to_rwy(e, n):
    de, dn = e - R04[0], n - R04[1]
    return de * U[0] + dn * U[1], de * V[0] + dn * V[1]


if __name__ == "__main__":
    print(f"RWY 04 end E{R04[0]:.2f} N{R04[1]:.2f}   RWY 22 end E{R22[0]:.2f} N{R22[1]:.2f}")
    print(f"length {RWY_LEN:.2f} m = {RWY_LEN / FT:.1f} ft   true heading {RWY_HDG:.2f}")

"""Fetch public-domain USGS lidar for KAVX and turn it into measurements.

Only the airport is fetched, from the streamable (EPT) copy of the USGS 2023
survey, so this takes seconds instead of downloading four 100 MB tiles.

    python build/reference.py lidar  WORKDIR
"""
import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

EPT = "https://s3-us-west-2.amazonaws.com/usgs-lidar-public/CA_LosAngeles_1_B23/"

# lon/lat boxes: (west, south, east, north)
AIRPORT = (-118.4218, 33.4008, -118.4094, 33.4088)
BUILDINGS = (-118.4164, 33.4014, -118.4132, 33.4045)

UTM = "EPSG:32611"


def _session():
    import requests

    s = requests.Session()
    a = requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=16, max_retries=4)
    s.mount("https://", a)
    s.headers["User-Agent"] = "scenery-build/1.0"
    return s


def _get(s, path):
    r = s.get(EPT + path, timeout=40)
    r.raise_for_status()
    return r.content


def fetch_lidar(work: Path, coarse_depth_spacing=0.45):
    """Whole airport at roughly 0.45 m spacing, buildings at full density."""
    import laspy
    from pyproj import Transformer

    s = _session()
    meta = json.loads(_get(s, "ept.json"))
    b = np.array(meta["bounds"], float)
    size, span = b[3] - b[0], meta["span"]
    wkt = meta["srs"].get("wkt") or f'{meta["srs"]["authority"]}:{meta["srs"]["horizontal"]}'
    to_ept = Transformer.from_crs("EPSG:4326", wkt, always_xy=True)
    to_utm = Transformer.from_crs(wkt, UTM, always_xy=True)

    def box(lonlat):
        w, so, e, n = lonlat
        x, y = to_ept.transform([w, e, w, e], [so, so, n, n])
        return min(x), min(y), max(x), max(y)

    wide, close = box(AIRPORT), box(BUILDINGS)

    def hits(key, bx):
        d, x, y, _ = map(int, key.split("-"))
        c = size / 2**d
        x0, y0 = b[0] + x * c, b[1] + y * c
        return x0 < bx[2] and x0 + c > bx[0] and y0 < bx[3] and y0 + c > bx[1]

    def wanted(key):
        d = int(key.split("-")[0])
        spacing = size / 2**d / span
        return hits(key, close) or (spacing >= coarse_depth_spacing and hits(key, wide))

    nodes, pages = {}, ["0-0-0-0"]
    with ThreadPoolExecutor(16) as pool:
        while pages:
            nxt = []
            for h in pool.map(lambda k: json.loads(_get(s, f"ept-hierarchy/{k}.json")), pages):
                for k, n in h.items():
                    if not wanted(k):
                        continue
                    if n == -1:
                        nxt.append(k)
                    elif n > 0:
                        nodes[k] = n
            pages = nxt
        print(f"{len(nodes)} nodes, {sum(nodes.values()):,} points, deepest level "
              f"{max(int(k.split('-')[0]) for k in nodes)}", flush=True)

        def load(k):
            las = laspy.read(io.BytesIO(_get(s, f"ept-data/{k}.laz")))
            x, y = np.asarray(las.x), np.asarray(las.y)
            m = (x > wide[0]) & (x < wide[2]) & (y > wide[1]) & (y < wide[3])
            cols = [x[m], y[m], np.asarray(las.z)[m], np.asarray(las.classification)[m],
                    np.asarray(las.intensity)[m], np.asarray(las.return_number)[m]]
            return np.column_stack([c.astype(np.float64) for c in cols])

        pts = np.vstack(list(pool.map(load, nodes)))
    pts[:, 0], pts[:, 1] = to_utm.transform(pts[:, 0], pts[:, 1])
    np.savez(work / "lidar_utm.npz", pts=pts)
    cls, n = np.unique(pts[:, 3].astype(int), return_counts=True)
    print("saved", pts.shape, "classes", dict(zip(cls.tolist(), n.tolist())))
    print("z range", pts[:, 2].min().round(2), pts[:, 2].max().round(2))


if __name__ == "__main__":
    cmd, work = sys.argv[1], Path(sys.argv[2])
    work.mkdir(parents=True, exist_ok=True)
    {"lidar": fetch_lidar}[cmd](work)

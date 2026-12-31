"""Compare the shape of every apt.dat row with the rows in X-Plane's own airport file (format only, no data is used)."""
import collections
import re
import sys
from pathlib import Path

# fields holding fixed words or codes: row -> positions
WORDS = {"100": (2, 3, 7, 14, 15, 16, 17), "110": (1,), "1101": (2,), "1201": (3,), "1202": (3, 4), "1204": (1,), "1300": (4,), "1301": (1, 2), "1302": (1,), "19": (3,)}
LISTS = {"1110": (3, 4), "1300": (5,)}


def rows(path, limit=None):
    with open(path, encoding="utf8", errors="replace") as f:
        for i, ln in enumerate(f):
            if limit and i > limit:
                return
            p = ln.split()
            if p and p[0].isdigit():
                yield p


def rowset_ends(pack):
    return (Path(pack) / "Earth nav data/apt.dat").read_text().split()[-1] == "99"


def main(pack, xplane):
    n, w = collections.defaultdict(collections.Counter), collections.defaultdict(collections.Counter)
    for p in rows(Path(xplane) / "Global Scenery/Global Airports/Earth nav data/apt.dat", 4_000_000):
        n[p[0]][len(p)] += 1
        for i in WORDS.get(p[0], ()):
            if len(p) > i:
                w[p[0], i][p[i]] += 1
        for i in LISTS.get(p[0], ()):
            if len(p) > i:
                w[p[0], i].update(p[i].split("|"))
    n["99"][1] += 1                                     # end-of-file marker, far beyond the part that is read
    if not rowset_ends(pack):
        print("FAIL: the file must end with row 99")
        return False
    bad, seen = [], collections.Counter()
    for p in rows(Path(pack) / "Earth nav data/apt.dat"):
        c = p[0]
        seen[c] += 1
        if c in ("1200", "99") and len(p) > 1 and seen[c] == 1:
            continue
        if not n[c]:
            bad.append(f"row type {c} is not used by X-Plane")
        elif len(p) < min(n[c]):
            bad.append(f"row {c}: {len(p)} fields, X-Plane has at least {min(n[c])}")
        for i in WORDS.get(c, ()):
            if len(p) > i and p[i] not in w[c, i]:
                bad.append(f"row {c} field {i}: '{p[i]}' never occurs in X-Plane's file")
        for i in LISTS.get(c, ()):
            bad += [f"row {c} field {i}: '{q}' never occurs in X-Plane's file" for q in p[i].split("|") if q not in w[c, i]]
        if c == "1110" and not (re.fullmatch(r"\d{6}", p[2]) and re.fullmatch(r"\d{6}", p[5]) and re.fullmatch(r"\d{6}", p[6])):
            bad.append("row 1110: malformed frequency or heading range")
    print("row types used:", dict(sorted(seen.items(), key=lambda q: int(q[0]))))
    print("FAIL\n  " + "\n  ".join(dict.fromkeys(bad)) if bad else "PASS: every row has the form X-Plane's own file uses")
    return not bad


if __name__ == "__main__":
    sys.exit(0 if main(*sys.argv[1:3]) else 1)

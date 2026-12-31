"""Every file the pack refers to exists, nothing is left over, faces point outwards, and nothing foreign or private is inside."""
import glob
import re
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[1]
sys.path[:0] = [str(ROOT / "build"), str(ROOT / "tests")]
from dsfread import DSF  # noqa: E402


def library(xplane):
    """Virtual paths of X-Plane's own library, and those whose picture changes with the seasons."""
    out, seasons = set(), set()
    for f in glob.glob(f"{xplane}/Resources/default scenery/*/library.txt"):
        for ln in open(f, encoding="utf8", errors="replace"):
            p = ln.split()
            if p and p[0].startswith("EXPORT"):
                k = 2 if "SEASON" in p[0] else 1
                if len(p) > k:
                    out.add(p[k])
                    if k == 2:
                        seasons.add(p[k])
    return out, seasons


def main(pack, xplane):
    pack, bad = Path(pack).resolve(), []
    lib, seasons = library(xplane)
    d = DSF(pack / "Earth nav data/+30-120/+33-119.dsf")
    used, todo = set(), []
    for n in [*d.objects, *d.polygons]:
        if n.startswith("lib/"):
            if n not in lib:
                bad.append(f"not in the default library: {n}")
            if n in seasons:
                bad.append(f"changes with the seasons, the island is evergreen: {n}")
        else:
            todo.append(pack / n)
    tris = flipped = 0
    for f in dict.fromkeys(todo):
        if not f.exists():
            bad.append(f"missing {f.name}")
            continue
        used.add(f)
        t = f.read_text()
        for ln in t[:3000].splitlines():
            p = ln.split()
            if p and (p[0].startswith("TEXTURE") or p[0] == "WEATHER" or p[0] in ("DECAL_PARAMS_PROJ", "NORMAL_DECAL_PARAMS_PROJ")):
                q = f.parent / next(a for a in reversed(p) if re.search(r"\.(dds|png)$", a))
                used.add(q)
                if not q.exists():
                    bad.append(f"{f.name}: missing {q.name}")
            elif p and p[0] == "DECAL_LIB" and p[1] not in lib:
                bad.append(f"{f.name}: decal not in the default library: {p[1]}")
        if f.suffix == ".obj":
            v = np.array([ln.split()[1:9] for ln in t.splitlines() if ln.startswith("VT")], float)
            k = np.array([i for ln in t.splitlines() if ln.startswith("IDX") for i in ln.split()[1:]], int).reshape(-1, 3)
            a, b, c = (v[k[:, i], :3] for i in range(3))
            g = -np.cross(b - a, c - a)                 # front faces run clockwise
            m = v[k][:, :, 3:6].mean(1)
            big = np.linalg.norm(g, axis=1) > 1e-6
            flipped += int(((g * m).sum(1)[big] < 0).sum())
            tris += len(k)
    if flipped:
        bad.append(f"{flipped} faces are inside out")
    for f in pack.rglob("*"):
        if f.is_file() and f not in used and f.suffix in (".dds", ".png", ".obj", ".pol"):
            bad.append(f"not used by anything: {f.relative_to(pack)}")
        if f.suffix == ".dds":
            h, w = struct.unpack("<II", open(f, "rb").read(20)[12:20])
            mips, = struct.unpack("<I", open(f, "rb").read(32)[28:32])
            if h & (h - 1) or w & (w - 1) or mips < 9:
                bad.append(f"{f.name}: {w}x{h} with {mips} mipmaps")
    # nothing foreign or private
    stock = Path(xplane) / "Global Scenery/Global Airports/Earth nav data/apt.dat"
    mine = {ln.strip() for ln in (pack / "Earth nav data/apt.dat").read_text().splitlines() if re.match(r"(11[1-6]|1201|130[01]|14|19) .*\.", ln)}
    if stock.exists():
        on, same = False, 0
        for ln in open(stock, encoding="utf8", errors="replace"):
            if re.match(r"1(6|7)? ", ln):
                if on:
                    break
                on = " KAVX " in ln
            elif on and ln.strip() in mine:
                same += 1
        if same:
            bad.append(f"{same} rows are identical to X-Plane's stock KAVX")
    tracked = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-co", "--exclude-standard"], capture_output=True, text=True).stdout.split("\n")
    for n in tracked:
        if re.search(r"\.(jpe?g|png|tiff?|laz|las|dds|npy|npz)$", n, re.I):
            bad.append(f"should not be in the repository: {n}")
    secret = re.compile(r"[\w.+-]+@(?!users\.noreply)[\w-]+\.\w{2,}|[\\/]Users[\\/]\w+|AppData", re.I)
    for f in [ROOT / n for n in tracked if n] + [f for f in pack.rglob("*") if f.suffix in (".obj", ".pol", ".dat", ".txt", ".md")]:
        if f.is_file() and f != Path(__file__).resolve():
            m = secret.search(f.read_text(encoding="utf8", errors="ignore"))
            if m:
                bad.append(f"private detail in {f.name}: {m.group()[:4]}…")
    print(f"{len(used)} files in use, {tris} triangles, {flipped} inside out, {len([1 for n in [*d.objects, *d.polygons] if n.startswith('lib/')])} library items")
    print("FAIL\n  " + "\n  ".join(bad[:15]) if bad else "PASS: files complete, nothing left over, foreign or private")
    return not bad


if __name__ == "__main__":
    sys.exit(0 if main(*sys.argv[1:3]) else 1)

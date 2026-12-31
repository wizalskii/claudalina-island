"""Finish the pack: drop files nothing uses, add the notes for users, and zip it.

    python build/package.py PACKDIR VERSION
"""
import re
import shutil
import sys
import zipfile
from pathlib import Path

from dsfread import DSF

ROOT = Path(__file__).parents[1]
NOTES = """KAVX - Catalina Airport in the Sky, for X-Plane 12
Version {v}

INSTALL
Copy the whole folder "{name}" into X-Plane 12/Custom Scenery and start X-Plane.
X-Plane adds it to scenery_packs.ini by itself. No other add-ons are needed.

GOOD TO KNOW
- The pack does not change the terrain. X-Plane's default terrain puts this airport 60 to 90 ft too low.
  A satellite or custom mesh for the area gives a much better slope.
- The real runway has no working edge lights. The ones here follow the FAA's standard layout.
- For flight simulation only. Not for real-world navigation.

LICENSE
Copyright 2026 wizalskii. Creative Commons BY-NC-ND 4.0, see LICENSE.txt.
Share it unchanged and for free, with credit. For anything else, ask first:
https://github.com/wizalskii/claudalina-island/issues

Sources and estimated details are listed in CREDITS.md.
https://github.com/wizalskii/claudalina-island
"""


def used(pack):
    d = DSF(pack / "Earth nav data/+30-120/+33-119.dsf")
    u = set()
    for n in [*d.objects, *d.polygons]:
        f = pack / n
        if f.exists():
            u.add(f)
            u |= {f.parent / m for m in re.findall(r"\S+\.(?:dds|png)\b", f.read_text()[:3000])}
    return u


def main(pack, version):
    pack = Path(pack)
    u = used(pack)
    for f in [*pack.glob("objects/*"), *pack.glob("ground/*")]:
        if f not in u:
            print("dropped", f.name)
            f.unlink()
    (pack / "README.txt").write_text(NOTES.format(v=version, name=pack.name), newline="\r\n")
    shutil.copy(ROOT / "CREDITS.md", pack / "CREDITS.md")
    shutil.copy(ROOT / "LICENSE.md", pack / "LICENSE.txt")
    z = pack.parent / f"claudalina-island-{version}.zip"
    files = sorted(f for f in pack.rglob("*") if f.is_file())
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED, compresslevel=5) as a:
        for f in files:
            a.write(f, Path(pack.name) / f.relative_to(pack))
    print(f"{z.name}: {len(files)} files, {sum(f.stat().st_size for f in files) / 1e6:.0f} MB, zipped {z.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main(*sys.argv[1:3])

"""Turn Blender's baked channels into the textures X-Plane reads.

    python build/buildings/compose.py NAME BAKEDIR OUTDIR TEXCONV [normal_size] [lit_size]

NAME.dds       colour with baked shading (DXT1, all mip levels)
NAME_NML.png   red/green = surface direction, blue = base reflectance, alpha = gloss
NAME_LIT.dds   what lamps and lit windows add at night
"""
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np


GAIN = 1.8                                              # stored brighter, shown dimmer: hides compression steps


def lin(x):
    return np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4)


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= .0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - .055)


def fill(img, mask):
    """Spread colours into unused texture space so smaller mip levels never pick up black."""
    pyr = [(img * mask[..., None], mask.astype(np.float32))]
    while min(pyr[-1][1].shape) > 2:
        c, m = pyr[-1]
        h, w = m.shape
        m2 = cv2.resize(m, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        c2 = cv2.resize(c, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        pyr.append((c2, m2))
    c, m = pyr[-1]
    out = c / np.maximum(m, 1e-6)[..., None]
    for c, m in pyr[-2::-1]:
        up = cv2.resize(out, (m.shape[1], m.shape[0]), interpolation=cv2.INTER_LINEAR)
        k = np.clip(m, 0, 1)[..., None]
        out = np.where(k > 1e-3, c / np.maximum(k, 1e-3) * k + up * (1 - k), up)
    return out


def load(p):
    a = cv2.imread(str(p), cv2.IMREAD_UNCHANGED).astype(np.float32) / (65535 if "16" in str(cv2.imread(str(p), cv2.IMREAD_UNCHANGED).dtype) else 255)
    return cv2.cvtColor(a, cv2.COLOR_BGRA2RGBA) if a.shape[2] == 4 else cv2.cvtColor(a, cv2.COLOR_BGR2RGB)


def dds(png, out, texconv, fmt="BC1_UNORM", dither=False):
    r = subprocess.run([texconv, "-nologo", "-y", "-dx9", "-f", fmt, "-m", "0", *(["-bc", "d"] if dither else []), "-o", str(out), str(png)], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(r.stdout + r.stderr)


def main(name, bake, out, texconv, nsize=2048, lsize=2048):
    bake, out = Path(bake), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    c = load(bake / f"{name}_color.png")
    pbr, nrm, ao, lit = (load(bake / f"{name}_{k}.png") for k in ("pbr", "normal", "ao", "lit"))
    m = (c[..., 3] > .5).astype(np.float32)
    shade = 1 - (1 - ao[..., :1]) * .78 * pbr[..., 2:3]
    col = fill(lin(c[..., :3]) * shade, m)
    col = srgb(col)
    tmp = bake / f"{name}.png"
    cv2.imwrite(str(tmp), cv2.cvtColor((col * 255 + .5).astype(np.uint8), cv2.COLOR_RGB2BGR))
    dds(tmp, out, texconv)
    # normals, reflectance and gloss
    n = nrm[..., :3] * 2 - 1
    n = fill(n, m)
    pb = fill(pbr[..., :3], m)
    h = (nsize, nsize)
    n, pb = cv2.resize(n, h, interpolation=cv2.INTER_AREA), cv2.resize(pb, h, interpolation=cv2.INTER_AREA)
    L = np.linalg.norm(n, axis=2, keepdims=True)
    n = n / np.maximum(L, 1e-4)
    rough = np.clip(np.sqrt(pb[..., 0] ** 2 + np.clip(1 - L[..., 0], 0, .3) * .5), 0, 1)      # bumps lost in shrinking become roughness
    N = np.dstack([n[..., 0] * .5 + .5, n[..., 1] * .5 + .5, pb[..., 1], 1 - rough])
    cv2.imwrite(str(out / f"{name}_NML.png"), cv2.cvtColor((np.clip(N, 0, 1) * 255 + .5).astype(np.uint8), cv2.COLOR_RGBA2BGRA), [cv2.IMWRITE_PNG_COMPRESSION, 9])
    # night
    lm = (lit[..., 3] > .5).astype(np.float32)
    g = lin(lit[..., :3])
    s = lit.shape[0]
    for u0, v0, u1, v1 in np.load(bake.parent / f"{name}_shared.npy"):   # copies must not glow because one of them sat near a lamp
        g[max(0, int((1 - v1) * s) - 4):int((1 - v0) * s) + 5, max(0, int(u0 * s) - 4):int(u1 * s) + 5] = 0
    g = fill(g, lm) * GAIN
    g = cv2.resize(g, (lsize, lsize), interpolation=cv2.INTER_AREA)
    tmp2 = bake / "composed" / f"{name}_LIT.png"          # own folder: on Windows this name equals the baked NAME_lit.png
    tmp2.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(tmp2), cv2.cvtColor((srgb(g) * 255 + .5).astype(np.uint8), cv2.COLOR_RGB2BGR))
    dds(tmp2, out, texconv, dither=True)
    print(f"{name}: used {m.mean():.0%}, mean colour {np.round(col[m > 0].mean(0) * 255).astype(int).tolist()}, shade {float(shade[m > 0].mean()):.2f}, "
          f"gloss {float(N[..., 3].mean()):.2f}, refl {float(N[..., 2].mean()):.3f}, lit>5% {float((g.max(2) > .05).mean()):.1%}, normal z {float(np.sqrt(np.clip(1 - n[..., 0] ** 2 - n[..., 1] ** 2, 0, 1)).mean()):.3f}")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(*a[:4], *map(int, a[4:]))

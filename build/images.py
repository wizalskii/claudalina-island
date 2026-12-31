"""Draw the signs, ceramic tiles and artwork used on the buildings.

Everything here is drawn from scratch. The Conservancy's logo is not copied; a
plain ring stands in for it.
    python build/images.py OUTDIR
"""
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import lettering

FONTS = Path("C:/Windows/Fonts")
rng = np.random.default_rng(5)


def font(name, px):
    return ImageFont.truetype(str(FONTS / name), px)


def text(d, xy, s, f, fill, anchor="mm", spacing=0):
    if not spacing:
        return d.text(xy, s, font=f, fill=fill, anchor=anchor)
    w = [d.textlength(c, font=f) + spacing for c in s]
    x = xy[0] - (sum(w) - spacing) / 2
    for c, q in zip(s, w):
        d.text((x, xy[1]), c, font=f, fill=fill, anchor="lm")
        x += q


def ceramic(i, n=256):
    """Eight painted wall-tile patterns."""
    pal = [((38, 56, 92), (120, 150, 185), (24, 34, 58)), ((210, 218, 214), (52, 120, 128), (40, 70, 90)),
           ((196, 186, 150), (40, 96, 70), (176, 120, 40)), ((44, 60, 52), (190, 170, 96), (120, 60, 40)),
           ((206, 200, 176), (46, 70, 120), (180, 110, 44)), ((190, 96, 44), (30, 26, 28), (226, 190, 120)),
           ((222, 224, 226), (46, 78, 150), (120, 150, 200)), ((176, 186, 196), (92, 108, 124), (225, 228, 230))][i]
    y, x = np.mgrid[0:n, 0:n] / (n - 1) * 2 - 1
    r, t = np.hypot(x, y), np.arctan2(y, x)
    im = np.ones((n, n, 3)) * pal[0]
    k = 4 if i % 2 else 8
    if i == 5:                                          # stepped orange and black bands
        s = np.floor((np.abs(x) * 3.2)) / 3.2
        im[(y > -.55 + s * .5) & (y < .05 + s * .5)] = pal[1]
        im[(np.abs(y - .55) < .16) & (np.abs(x) < .7)] = pal[2]
        im[(y < -.62) & (np.floor(x * 6) % 2 == 0)] = pal[2]
    elif i == 7:
        w = np.sin(8 * t) * .5 + np.cos(r * 16) * .7 + np.cos(x * 14) * np.cos(y * 14)
        im[w > .35] = pal[1]
        im[(w > -.1) & (w < .1)] = pal[2]
    else:
        im[r < .62 + .26 * np.cos(k * t)] = pal[1]
        im[r < .34 + .16 * np.cos(k * t + math.pi)] = pal[2]
        im[r < .13] = pal[0]
        im[(np.abs(x) + np.abs(y) > 1.52)] = pal[2]
    im[np.maximum(np.abs(x), np.abs(y)) > .93] = np.array(pal[0]) * .55
    im += rng.normal(0, 5, (n, n, 1))
    return Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.1))


COAST = [(-118.605, 33.478), (-118.585, 33.480), (-118.560, 33.476), (-118.540, 33.480), (-118.522, 33.466), (-118.508, 33.455), (-118.497, 33.443),
         (-118.486, 33.448), (-118.474, 33.447), (-118.455, 33.433), (-118.436, 33.429), (-118.415, 33.426), (-118.395, 33.417), (-118.376, 33.411),
         (-118.364, 33.406), (-118.369, 33.394), (-118.356, 33.380), (-118.346, 33.369), (-118.334, 33.357), (-118.325, 33.346), (-118.313, 33.338),
         (-118.303, 33.322), (-118.308, 33.306), (-118.325, 33.299), (-118.350, 33.306), (-118.375, 33.312), (-118.405, 33.315), (-118.425, 33.319),
         (-118.452, 33.331), (-118.470, 33.346), (-118.487, 33.356), (-118.480, 33.372), (-118.474, 33.386), (-118.488, 33.402), (-118.500, 33.416),
         (-118.508, 33.430), (-118.520, 33.433), (-118.540, 33.440), (-118.560, 33.447), (-118.580, 33.458)]


def island_map(w=13.2, h=5.2, ppm=110):
    W, H = int(w * ppm), int(h * ppm)
    y, x = np.mgrid[0:H, 0:W]
    im = np.ones((H, W, 3)) * (150, 184, 196) + rng.normal(0, 3, (H, W, 1))
    lon, lat = np.array(COAST).T
    k = math.cos(math.radians(33.39))
    X, Y = (lon + 118.455) * k, -(lat - 33.386)
    a = math.radians(-22)                               # lay the island along the base
    X, Y = X * math.cos(a) - Y * math.sin(a), X * math.sin(a) + Y * math.cos(a)
    s = 9.6 * ppm / np.ptp(X)
    px = np.column_stack([W * .50 + X * s, H * .50 + Y * s])
    L = Image.new("L", (W, H), 0)
    ImageDraw.Draw(L).polygon([tuple(p) for p in px], fill=255)
    m = np.asarray(L) > 0
    dist = np.asarray(L.filter(ImageFilter.GaussianBlur(26)), float) / 255
    big = np.asarray(Image.fromarray((rng.random((H // 26, W // 26)) * 255).astype(np.uint8)).resize((W, H), Image.BICUBIC), float) / 255
    e = dist + (big - .5) * .55
    halo = (np.asarray(L.filter(ImageFilter.GaussianBlur(14)), float) > 40) & ~m
    im[halo] = (126, 178, 160)
    for th, c in ((-1, (112, 164, 120)), (.62, (120, 138, 74)), (.80, (92, 108, 58)), (.95, (66, 92, 70)), (1.08, (52, 82, 82))):
        im[m & (e > th)] = c
    im += rng.normal(0, 4, (H, W, 1))
    J = Image.fromarray(np.clip(im, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(J)
    q = lambda la, lo: tuple((lambda X, Y: (W * .5 + (X * math.cos(a) - Y * math.sin(a)) * s, H * .5 + (X * math.sin(a) + Y * math.cos(a)) * s))((lo + 118.455) * k, -(la - 33.386)))
    road = [(33.345, -118.328), (33.352, -118.345), (33.366, -118.362), (33.378, -118.382), (33.392, -118.402), (33.404, -118.414), (33.402, -118.432),
            (33.392, -118.452), (33.388, -118.470), (33.404, -118.482), (33.424, -118.490), (33.440, -118.497)]
    d.line([q(*p) for p in road], fill=(176, 120, 104), width=5, joint="curve")
    f = font("segoeprb.ttf", 27)
    for t, la, lo, dx, dy in (("Avalon", 33.345, -118.326, 58, -8), ("Two Harbors", 33.445, -118.497, 20, -44), ("Airport", 33.404, -118.414, 0, -32),
                              ("Little Harbor", 33.386, -118.474, -20, 46), ("West End", 33.478, -118.600, -10, -34), ("Long Point", 33.406, -118.364, 40, -34)):
        lx, ly = q(la, lo)
        d.text((lx + dx, ly + dy), t, font=f, fill=(44, 62, 92), anchor="mm")
    A = np.asarray(J, float)
    g = .305 * ppm                                      # glazed tiles and grout
    tx, ty = np.floor(x / g).astype(int), np.floor(y / g).astype(int)
    A = A * (1 + (rng.random((99, 99))[ty % 99, tx % 99] - .5) * .10)[..., None]
    line = (np.minimum(x % g, g - x % g) < 1.4) | (np.minimum(y % g, g - y % g) < 1.4)
    A[line] = A[line] * .35 + np.array((120, 112, 98)) * .65
    return Image.fromarray(np.clip(A, 0, 255).astype(np.uint8))


def sign_airport(w=2.34, h=.62, ppm=440):
    W, H = int(w * ppm), int(h * ppm)
    I = Image.new("RGB", (W, H), (238, 240, 240))
    d = ImageDraw.Draw(I)
    d.rounded_rectangle((5, 5, W - 6, H - 6), 10, outline=(44, 78, 140), width=12)
    text(d, (W * .44, H * .38), "Airport in the Sky", font("seguisb.ttf", int(H * .37)), (44, 52, 74))
    text(d, (W * .53, H * .74), "CATALINA ISLAND CONSERVANCY", font("segoeui.ttf", int(H * .155)), (60, 66, 84))
    c, r = (W * .925, H * .72), H * .105
    d.ellipse((c[0] - r, c[1] - r, c[0] + r, c[1] + r), outline=(60, 66, 84), width=4)
    return I


def sign_bus(w=1.5, h=.28, ppm=300):
    W, H = int(w * ppm), int(h * ppm)
    I = Image.new("RGB", (W, H), (70, 50, 40))
    text(ImageDraw.Draw(I), (W / 2, H / 2), "AIRPORT BUS LOADING AREA", font("seguisb.ttf", int(H * .36)), (226, 220, 200))
    return I


def nature(w=1.05, h=1.25, ppm=420):
    W, H = int(w * ppm), int(h * ppm)
    I = Image.new("RGB", (W, H), (226, 224, 218))
    d = ImageDraw.Draw(I)
    c, r = (W / 2, H * .30), H * .23
    for a in range(48):
        t = a / 48 * 2 * math.pi
        x, y = c[0] + math.cos(t) * r, c[1] + math.sin(t) * r
        d.ellipse((x - 8, y - 8, x + 8, y + 8), fill=(70, 112, 158) if a % 2 else (150, 176, 196))
    q = r * .48
    d.rectangle((c[0] - q, c[1] - q, c[0] + q, c[1] + q), fill=(196, 176, 112))
    d.ellipse((c[0] - q * .8, c[1] - q * .8, c[0] + q * .8, c[1] + q * .8), fill=(64, 140, 176))
    d.chord((c[0] - q * .8, c[1] - q * .8, c[0] + q * .8, c[1] + q * .8), 10, 170, fill=(60, 116, 84))
    for row, s in enumerate(("NATURE", "CENTER")):
        for i, ch in enumerate(s):
            x, y, b = W * (.115 + i * .154), H * (.70 + row * .17), W * .062
            d.rectangle((x - b, y - b, x + b, y + b), fill=(34, 58, 46))
            d.text((x, y), ch, font=font("seguisb.ttf", int(b * 1.5)), fill=(226, 224, 214), anchor="mm")
    return I


def mural(w=6.6, h=1.95, ppm=170):
    """Sea, hills and standing figures in flat paint."""
    W, H = int(w * ppm), int(h * ppm)
    y, x = np.mgrid[0:H, 0:W]
    im = np.zeros((H, W, 3))
    t = (y / H)[..., None]
    im[:] = np.array((112, 154, 190)) * (1 - t) + np.array((176, 200, 214)) * t
    ridge = lambda b, amp, s, ph: H * b + H * amp * (np.sin(x / W * s + ph) + .5 * np.sin(x / W * s * 2.3 + ph * 2))
    im[y > ridge(.56, .06, 9, 1)] = (120, 132, 120)
    im[y > ridge(.66, .05, 7, 3)] = (138, 128, 84)
    im[y > ridge(.80, .02, 12, 2)] = (86, 120, 150)
    I = Image.fromarray(im.astype(np.uint8))
    d = ImageDraw.Draw(I)
    r = np.random.default_rng(11)
    coats = [(66, 58, 52), (124, 96, 66), (52, 66, 88), (150, 132, 104), (88, 74, 58), (40, 44, 52), (118, 66, 50), (164, 154, 132)]
    for i in range(11):
        cx, hh = W * (.06 + i * .088), H * r.uniform(.70, .80)
        top, f = H * .97 - hh, hh / 7.4
        c, leg, skin = coats[r.integers(8)], coats[r.integers(8)], (168, 124, 96)
        d.polygon([(cx - f * .62, top + f * 3.8), (cx + f * .62, top + f * 3.8), (cx + f * .7, H * .965), (cx + f * .1, H * .965), (cx, top + f * 4.6), (cx - f * .1, H * .965), (cx - f * .7, H * .965)], fill=leg)
        d.polygon([(cx - f * .95, top + f * 1.55), (cx + f * .95, top + f * 1.55), (cx + f * .72, top + f * 4.1), (cx - f * .72, top + f * 4.1)], fill=c)
        for s in (-1, 1):
            d.line([(cx + s * f * .88, top + f * 1.8), (cx + s * f * 1.12, top + f * 2.9), (cx + s * f * (.9 if i % 3 else .3), top + f * 3.7)], fill=tuple(int(v * .86) for v in c), width=int(f * .42), joint="curve")
        d.ellipse((cx - f * .43, top + f * .35, cx + f * .43, top + f * 1.42), fill=skin)
        if i % 2:
            d.rectangle((cx - f * .75, top + f * .42, cx + f * .75, top + f * .55), fill=coats[(i * 3) % 8])
            d.rectangle((cx - f * .42, top + f * .05, cx + f * .42, top + f * .5), fill=coats[(i * 3) % 8])
        else:
            d.chord((cx - f * .47, top + f * .22, cx + f * .47, top + f * 1.2), 180, 360, fill=(58, 44, 36))
    return I.filter(ImageFilter.GaussianBlur(.9))


def exhibit(w=1.5, h=1.2, ppm=300):
    W, H = int(w * ppm), int(h * ppm)
    I = Image.new("RGB", (W, H), (58, 98, 130))
    d = ImageDraw.Draw(I)
    d.rectangle((0, 0, W, H * .17), fill=(36, 62, 88))
    text(d, (W / 2, H * .085), "CATALINA ISLAND", font("seguisb.ttf", int(H * .085)), (232, 228, 210))
    r = np.random.default_rng(3)
    for x0, y0, x1, y1, c in ((.05, .23, .46, .62, (134, 122, 78)), (.52, .23, .95, .48, (176, 156, 116)), (.52, .70, .95, .95, (92, 120, 84))):
        d.rectangle((W * x0, H * y0, W * x1, H * y1), fill=c)
        d.polygon([(W * x0, H * y1), (W * (x0 + (x1 - x0) * .4), H * (y0 + (y1 - y0) * .4)), (W * x1, H * y1)], fill=tuple(int(v * .7) for v in c))
    for i in range(9):
        d.line([(W * .05, H * (.67 + i * .032)), (W * r.uniform(.36, .46), H * (.67 + i * .032))], fill=(206, 214, 214), width=3)
    for i in range(5):
        d.line([(W * .52, H * (.52 + i * .032)), (W * r.uniform(.8, .95), H * (.52 + i * .032))], fill=(206, 214, 214), width=3)
    return I


def hangar_front(out, ppm=130):
    """Masks for the hangar lettering: red paint, navy paint, gray paint."""
    W, H = int(31.15 * ppm), int(5.4 * ppm)
    r, n, g = (Image.new("L", (W, H), 0) for _ in range(3))
    X, Y = (lambda s: s * ppm), (lambda z: H - z * ppm)
    lettering.draw(r, "Welcome", X(13.08), X(15.92), Y(3.24), heavy=.92)
    lettering.draw(r, "To", X(16.33), X(17.08), Y(3.24), heavy=.92)
    lettering.draw(n, "Catalina", X(9.15), X(15.17), Y(1.65), heavy=.95)
    lettering.draw(n, "Island", X(16.05), X(21.22), Y(1.65), heavy=.95)
    f = font("seguisb.ttf", int(.555 * ppm / .70))
    text(ImageDraw.Draw(r), (X(15.28), Y(.54 + .555 / 2)), "AIRPORT IN THE SKY", f, 255, spacing=.115 * ppm)
    d = ImageDraw.Draw(g)
    a, b = font("segoeui.ttf", int(.30 * ppm / .70)), font("seguisb.ttf", int(.30 * ppm / .70))
    for s0, w1, w2 in ((3.12, "RUNWAY LENGTH", "3000 ft"), (22.35, "ELEVATION", "1602 ft")):
        x, y = X(s0), Y(.34 + .15)
        for w, q in ((w1, a), (w2, b)):
            for ch in w:
                d.text((x, y), ch, font=q, fill=255, anchor="lm")
                x += d.textlength(ch, font=q) + .055 * ppm
            x += .20 * ppm
    Image.merge("RGB", (r, n, g)).save(out / "hangar_gable.png")
    # middle door: name plus a plain ring with a hill line; the real logo is not copied
    W, H = int(6.16 * ppm), int(6.3 * ppm)
    m = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(m)
    X, Y = (lambda s: s * ppm), (lambda z: H - z * ppm)
    c, q = (X(3.06), Y(2.92)), .60 * ppm
    d.ellipse((c[0] - q, c[1] - q, c[0] + q, c[1] + q), outline=255, width=int(.05 * ppm))
    d.line([(c[0] - q * .92, c[1] + q * .28), (c[0] - q * .30, c[1] - q * .22), (c[0] + q * .10, c[1] + q * .10), (c[0] + q * .45, c[1] - q * .05), (c[0] + q * .94, c[1] + q * .28)],
           fill=255, width=int(.05 * ppm), joint="curve")
    text(d, (X(3.08), Y(2.04)), "CATALINA ISLAND CONSERVANCY", font("seguisb.ttf", int(.215 * ppm / .70)), 255, spacing=.012 * ppm)
    z = Image.new("L", (W, H), 0)
    Image.merge("RGB", (z, m, z)).save(out / "hangar_door.png")


def flag(w=2.9, h=1.55, ppm=170):
    W, H = int(w * ppm), int(h * ppm)
    I = Image.new("RGB", (W, H), (214, 212, 206))
    d = ImageDraw.Draw(I)
    s = H / 13
    for i in range(0, 13, 2):
        d.rectangle((0, i * s, W, (i + 1) * s), fill=(150, 30, 40))
    cw, ch = W * .40, 7 * s
    d.rectangle((0, 0, cw, ch), fill=(34, 42, 82))
    for j in range(9):
        for i in range(6 if j % 2 == 0 else 5):
            x, y, q = cw * (i * 2 + (1 if j % 2 == 0 else 2)) / 12, ch * (j + 1) / 10, s * .31
            p = [(x + math.sin(k * math.pi / 5) * q * (1 if k % 2 == 0 else .4), y - math.cos(k * math.pi / 5) * q * (1 if k % 2 == 0 else .4)) for k in range(10)]
            d.polygon(p, fill=(220, 220, 216))
    return I


def gate_sign(w=2.66, h=.29, ppm=330):
    """Hanging timber sign of the gateway from the apron."""
    W, H = int(w * ppm), int(h * ppm)
    y, x = np.mgrid[0:H, 0:W]
    g = np.sin(y * .35 + np.sin(x * .004) * 3 + rng.normal(0, .25, (H, 1))) * 5 + rng.normal(0, 3, (H, W))
    I = Image.fromarray(np.clip(np.array((112, 62, 40)) + g[..., None], 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(I)
    d.rectangle((6, 6, W - 7, H - 7), outline=(76, 40, 27), width=5)
    text(d, (W * .58, H * .52), "Welcome to Airport in the Sky", font("seguisb.ttf", int(H * .50)), (50, 26, 19))
    q = H * .30
    c = (W * .105, H * .54)
    d.ellipse((c[0] - q, c[1] - q, c[0] + q, c[1] + q), outline=(50, 26, 19), width=5)
    d.line([(c[0] - q * 1.7, c[1] + q), (c[0] - q * .3, c[1] - q * .3), (c[0] + q * .3, c[1] + q * .3), (c[0] + q * .8, c[1] - q * .1), (c[0] + q * 1.7, c[1] + q)], fill=(50, 26, 19), width=6)
    return I


def fee_sign(w=.28, h=.42, ppm=560):
    W, H = int(w * ppm), int(h * ppm)
    I = Image.new("RGB", (W, H), (224, 230, 234))
    d = ImageDraw.Draw(I)
    d.rectangle((4, 4, W - 5, H - 5), outline=(38, 92, 150), width=4)
    for i, (s, k) in enumerate((("LANDING", .135), ("FEE", .17), ("PAY IN", .12), ("TOWER", .135))):
        text(d, (W / 2, H * (.17 + i * .215)), s, font("seguisb.ttf", int(H * k)), (34, 84, 142))
    return I


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for i in range(8):
        ceramic(i).save(out / f"deco{i}.png")
    for f in (sign_airport, sign_bus, nature, mural, exhibit, flag, gate_sign, fee_sign):
        f().save(out / f"{f.__name__}.png")
    island_map().save(out / "islandmap.png")
    hangar_front(out)
    print("images:", len(list(out.glob("*.png"))))


if __name__ == "__main__":
    main(sys.argv[1])

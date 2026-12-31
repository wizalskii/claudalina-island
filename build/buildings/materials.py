"""Blender materials for the buildings: CC0 photo textures plus procedural paint, dirt and wear.

Every material exposes color, roughness and reflectance separately so bake.py can
write exactly the channels X-Plane reads.
"""
import math
from pathlib import Path

import bpy

NO_AO = {"foundation", "lamp"}                          # never darkened by baked shading
GLASS = {"glass_dark", "glass_blind", "glass_sky", "glass_shop", "glass_grid", "door_glass"}


class G:
    """Tiny helper for wiring shader nodes."""

    def __init__(s, tree):
        s.t, s.n, s.l = tree, tree.nodes, tree.links
        s.n.clear()
        s.geo = s.n.new("ShaderNodeNewGeometry")
        s.pos = s.geo.outputs["Position"]
        u = s.n.new("ShaderNodeUVMap")
        u.uv_map = "metric"
        s.uv = u.outputs[0]
        a = s.n.new("ShaderNodeAttribute")
        a.attribute_name = "rnd"
        s.rnd = a.outputs["Fac"]
        a = s.n.new("ShaderNodeAttribute")
        a.attribute_name = "tint"
        s.tint = a.outputs["Color"]
        q = s.node("ShaderNodeSeparateXYZ", [s.uv])
        s.u, s.v = q.outputs[0], q.outputs[1]
        q = s.node("ShaderNodeSeparateXYZ", [s.pos])
        s.x, s.y, s.z = q.outputs
        s.nrm = None

    def put(s, sock, v):
        if isinstance(v, bpy.types.NodeSocket):
            s.l.new(v, sock)
        elif v is not None:
            if hasattr(sock.default_value, "__len__"):
                n = len(sock.default_value)
                v = (v,) * n if isinstance(v, (int, float)) else tuple(v)
                sock.default_value = (v + (1.0,) * n)[:n]
            else:
                sock.default_value = v

    def node(s, kind, inputs=(), **props):
        q = s.n.new(kind)
        for k, v in props.items():
            setattr(q, k, v)
        if isinstance(inputs, dict):
            for k, v in inputs.items():
                s.put(q.inputs[k], v)
        else:
            for i, v in enumerate(inputs):
                s.put(q.inputs[i], v)
        return q

    def m(s, op, a, b=None, c=None, clamp=False):
        return s.node("ShaderNodeMath", [a, b, c], operation=op, use_clamp=clamp).outputs[0]

    def mix(s, f, a, b, mode="MIX"):
        q = s.node("ShaderNodeMix", data_type="RGBA", blend_type=mode, clamp_factor=True)
        s.put(q.inputs[0], f)
        s.put(q.inputs[6], a)
        s.put(q.inputs[7], b)
        return q.outputs[2]

    def lerp(s, f, a, b):
        return s.m("ADD", s.m("MULTIPLY", s.m("SUBTRACT", 1.0, f), a), s.m("MULTIPLY", f, b))

    def ramp(s, x, a, b, lo=0.0, hi=1.0):
        """Smooth step from lo to hi while x goes from a to b."""
        q = s.node("ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
        for i, v in enumerate((x, a, b, lo, hi)):
            s.put(q.inputs[i], v)
        return q.outputs[0]

    def scale(s, vec, x, y=None, z=None):
        y = x if y is None else y
        z = x if z is None else z
        return s.node("ShaderNodeVectorMath", [vec, (x, y, z)], operation="MULTIPLY").outputs[0]

    def noise(s, vec, scale=1.0, detail=4, rough=.55, color=False, dist=0.0):
        q = s.node("ShaderNodeTexNoise", {"Vector": vec, "Scale": scale, "Detail": detail, "Roughness": rough, "Distortion": dist})
        return q.outputs[1 if color else 0]

    def white(s, *v):
        c = s.node("ShaderNodeCombineXYZ", list(v)).outputs[0]
        q = s.node("ShaderNodeTexWhiteNoise", noise_dimensions="3D")
        s.put(q.inputs["Vector"], c)
        return q.outputs["Value"], q.outputs["Color"]

    def image(s, path, size, vec=None, data=False, clip=False):
        im = bpy.data.images.load(str(path), check_existing=True)
        im.colorspace_settings.name = "Non-Color" if data else "sRGB"
        sx, sy = size if isinstance(size, tuple) else (size, size)
        q = s.node("ShaderNodeTexImage", {"Vector": s.scale(vec or s.uv, 1 / sx, 1 / sy)}, extension="EXTEND" if clip else "REPEAT")
        q.image = im
        return q.outputs["Color"]

    def cc0(s, name, size, chan, vec=None):
        f = next((CC0 / name).glob(f"*_{chan}.jpg"))
        return s.image(f, size, vec, data=chan != "Color")

    def grey(s, c):
        return s.node("ShaderNodeRGBToBW", [c]).outputs[0]

    def bump(s, h, dist, strength=1.0):
        q = s.node("ShaderNodeBump", {"Height": h, "Distance": dist, "Strength": strength})
        if s.nrm is not None:
            s.l.new(s.nrm, q.inputs["Normal"])
        s.nrm = q.outputs[0]

    def bevel(s, r=.012):
        q = s.node("ShaderNodeBevel", {"Radius": r}, samples=6)
        s.nrm = q.outputs[0]

    def nmap(s, c, strength=1.0):
        q = s.node("ShaderNodeNormalMap", {"Color": c, "Strength": strength})
        q.uv_map = "metric"
        s.nrm = q.outputs[0]

    def ao(s, dist, n=8):
        return s.node("ShaderNodeAmbientOcclusion", {"Distance": dist}, samples=n).outputs["AO"]


CC0 = IMG = None


# ---- recipes: return color, roughness, reflectance (metalness channel), emission strength
def stucco(g, lump=False):
    g.bevel(.03 if lump else .014)
    P = g.pos
    if lump:                                            # hand-thrown plaster
        v = g.node("ShaderNodeTexVoronoi", {"Vector": P, "Scale": 6.5, "Smoothness": .55}, feature="SMOOTH_F1").outputs["Distance"]
        g.bump(g.m("ADD", v, g.m("MULTIPLY", g.noise(P, 9, 3), .8)), .035, 1.0)
    else:
        g.bump(g.noise(P, 2.6, 5, .5, dist=.6), .030, .9)
        g.bump(g.noise(P, 14, 4, .6), .006, .8)
    g.bump(g.grey(g.cc0("Plaster003", 1.6, "Displacement")), .004, .9)
    tex = g.grey(g.cc0("Plaster001", 2.2, "Color"))
    c = g.mix(g.noise(P, .7, 3), (.74, .715, .665), (.80, .785, .75))
    c = g.mix(.55, c, g.mix(g.m("MULTIPLY", tex, 1.25), (.55, .5, .45), (1.05, 1.04, 1.02)), "MULTIPLY")
    run = g.noise(g.scale(P, 5.5, 5.5, .35), 1, 5, .6)    # rain streaks
    c = g.mix(g.ramp(run, .56, .78, 0, .34), c, (.46, .42, .36))
    low = g.ramp(g.m("SUBTRACT", g.z, g.m("MULTIPLY", g.noise(P, 2.2, 4), .55)), -.12, .42, .62, 0)
    c = g.mix(low, c, (.36, .285, .215))                # splashed soil near the ground
    c = g.mix(g.ramp(g.ao(.30), .30, .95, .42, 0), c, (.33, .30, .26))
    crack = g.node("ShaderNodeTexVoronoi", {"Vector": g.node("ShaderNodeVectorMath", [g.scale(P, .62), g.scale(g.noise(P, 1.6, 5, .6, True), .55)], operation="ADD").outputs[0], "Scale": 1.0},
                   feature="DISTANCE_TO_EDGE").outputs["Distance"]
    line = g.m("MULTIPLY", g.ramp(crack, .0, .0055, 1, 0), g.ramp(g.noise(P, .45, 2), .55, .66))
    c = g.mix(g.m("MULTIPLY", line, .55), c, (.30, .27, .24))
    return g.mix(1, c, g.tint, "MULTIPLY"), .88, .035


def wood(g, base=(.092, .043, .032), worn=(.17, .105, .085), wear=.5, plank=None):
    g.bevel(.006)
    grain = g.noise(g.scale(g.uv, 1.4, 34, 1), 1, 6, .62, dist=.4)
    big = g.noise(g.pos, 2.4, 3)
    c = g.mix(big, tuple(v * .72 for v in base), tuple(min(1, v * 1.25) for v in base))
    c = g.mix(g.ramp(grain, .45, .72, 0, .5), c, tuple(v * .45 for v in base))
    c = g.mix(g.m("MULTIPLY", g.ramp(g.noise(g.scale(g.uv, 1.1, 9, 1), 1.7, 6, .7), .55, .74), wear), c, worn)
    c = g.mix(.35, c, g.mix(g.rnd, (.70, .70, .72), (1.25, 1.2, 1.15)), "MULTIPLY")
    g.bump(grain, .004, .8)
    if plank:
        e = g.m("PINGPONG", g.v, plank / 2)
        gap = g.ramp(e, .0, .008, 1, 0)
        c = g.mix(g.m("MULTIPLY", gap, .9), c, (.012, .009, .008))
        g.bump(g.m("SUBTRACT", 1, gap), .012, 1)
    c = g.mix(g.ramp(g.ao(.10), .35, .95, .45, 0), c, (.022, .015, .012))
    return c, g.lerp(grain, .62, .82), .035


def clay(g, r, grime=1.0):
    """Colour of one fired-clay tile; r picks the tile."""
    q = g.node("ShaderNodeValToRGB", [r])
    e = q.color_ramp
    e.interpolation = "CONSTANT"
    pal = [(.40, .118, .052), (.47, .155, .075), (.33, .088, .043), (.52, .205, .105), (.29, .082, .046), (.44, .128, .056), (.38, .145, .085),
           (.24, .075, .045), (.49, .175, .088), (.36, .098, .046)]
    while len(e.elements) < len(pal):
        e.elements.new(.5)
    for i, p in enumerate(pal):
        e.elements[i].position = i / len(pal)
        e.elements[i].color = (*p, 1)
    n = g.noise(g.pos, 16, 5, .65)
    c = g.mix(.6, q.outputs[0], g.mix(n, (.45, .42, .42), (1.5, 1.45, 1.4)), "MULTIPLY")
    c = g.mix(g.m("MULTIPLY", g.ramp(g.noise(g.pos, 5.2, 6, .72), .56, .70, 0, .62), grime), c, (.075, .052, .043))   # soot and algae
    c = g.mix(g.m("MULTIPLY", g.ramp(g.noise(g.pos, 23, 4, .7), .64, .73, 0, .75), grime), c, (.42, .39, .32))          # lichen
    return c


def tile(g):
    c = clay(g, g.m("FRACT", g.m("MULTIPLY", g.rnd, 7.77)))
    f = g.m("FRACT", g.m("DIVIDE", g.v, .36))
    c = g.mix(g.ramp(f, .72, 1.0, 0, .55), c, (.10, .045, .03))
    c = g.mix(g.ramp(g.ao(.12), .25, .9, .7, 0), c, (.05, .024, .017))
    g.bump(g.noise(g.pos, 45, 4, .6), .003, .8)
    return c, .82, .035


def tile_far(g):
    """Same roof drawn flat, for the distant versions."""
    ux, vy = g.m("DIVIDE", g.u, .235), g.m("DIVIDE", g.v, .36)
    col = g.m("FLOOR", ux)
    off = g.white(col, 3.0, 1.0)[0]
    row = g.m("FLOOR", g.m("ADD", vy, off))
    x = g.m("SUBTRACT", g.m("MULTIPLY", g.m("FRACT", ux), 2), 1)
    h = g.m("SQRT", g.m("MAXIMUM", g.m("SUBTRACT", 1, g.m("MULTIPLY", g.m("MULTIPLY", x, x), 1.75)), 0))
    fy = g.m("FRACT", g.m("ADD", vy, off))
    c = clay(g, g.white(col, row, 0.0)[0])
    c = g.mix(g.ramp(h, .0, .55, .85, 0), c, (.050, .024, .017))
    c = g.mix(g.ramp(fy, .90, 1.0, 0, .6), c, (.05, .024, .017))
    g.bump(g.m("ADD", h, g.m("MULTIPLY", fy, -.18)), .075, 1)
    return c, .84, .035


def tile_pan(g):
    c = g.mix(.45, clay(g, .55), (.10, .04, .026))
    return g.mix(g.ramp(g.ao(.14), .2, .9, .75, 0), c, (.035, .018, .013)), .88, .035


def tile_end(g):
    return g.mix(g.noise(g.uv, 9, 4), (.055, .022, .015), (.26, .10, .055)), .9, .035


def tile_floor(g):
    s = .305
    a, b = g.m("DIVIDE", g.u, s), g.m("DIVIDE", g.v, s)
    r = g.white(g.m("FLOOR", a), g.m("FLOOR", b), 1.0)[0]
    e = g.m("MINIMUM", g.m("PINGPONG", a, .5), g.m("PINGPONG", b, .5))
    c = g.mix(r, (.27, .088, .052), (.42, .155, .095))
    c = g.mix(.6, c, g.mix(g.noise(g.pos, 7, 5, .6), (.6, .6, .62), (1.35, 1.3, 1.25)), "MULTIPLY")
    c = g.mix(g.ramp(g.noise(g.pos, 1.3, 5, .65), .52, .72, 0, .5), c, (.36, .27, .20))
    gr = g.ramp(e, .012, .024, 1, 0)
    g.bump(g.m("SUBTRACT", 1, gr), .004, 1)
    return g.mix(gr, c, (.30, .25, .20)), g.lerp(g.noise(g.pos, 5, 3), .45, .75), .04


def stone(g):
    P = g.node("ShaderNodeVectorMath", [g.scale(g.pos, 4.4, 4.4, 6.4), g.scale(g.noise(g.pos, 6, 3, .5, True), .55)], operation="ADD").outputs[0]
    v = g.node("ShaderNodeTexVoronoi", {"Vector": P, "Scale": .72, "Randomness": .95})
    e = g.node("ShaderNodeTexVoronoi", {"Vector": P, "Scale": .72, "Randomness": .95}, feature="DISTANCE_TO_EDGE").outputs["Distance"]
    r = g.node("ShaderNodeSeparateColor", [v.outputs["Color"]]).outputs[0]
    c = g.mix(r, (.13, .095, .070), (.36, .285, .205))
    c = g.mix(g.ramp(g.node("ShaderNodeSeparateColor", [v.outputs["Color"]]).outputs[1], .6, .95, 0, .6), c, (.24, .235, .22))
    c = g.mix(.75, c, g.mix(g.noise(g.pos, 19, 6, .7), (.45, .44, .44), (1.6, 1.55, 1.5)), "MULTIPLY")
    joint = g.ramp(e, .02, .085, 1, 0)
    c = g.mix(g.m("MULTIPLY", joint, .82), c, (.085, .070, .056))
    g.bump(g.m("ADD", g.ramp(e, .0, .22), g.m("MULTIPLY", g.noise(g.pos, 12, 5, .65), .5)), .065, 1)
    return c, .9, .035


def glass(kind):
    def f(g):
        up = g.m("SUBTRACT", g.z, g.m("FLOOR", g.z))
        n = g.noise(g.scale(g.pos, 1.2, 1.2, .8), 1.5, 3)
        em = 0.0
        if kind == "dark":
            c = g.mix(n, (.010, .014, .018), (.040, .050, .058))
        elif kind == "sky":                                # looks through the cab to bright sky
            c = g.mix(g.ramp(n, .35, .7), (.030, .055, .075), (.095, .150, .185))
        elif kind == "blind":                              # white blinds and one teal curtain
            pane = g.m("FLOOR", g.m("DIVIDE", g.u, .787))
            sl = g.m("FRACT", g.m("DIVIDE", g.v, .052))
            b = g.mix(g.ramp(sl, .55, .95), (.52, .55, .55), (.20, .24, .26))
            fold = g.m("ADD", .72, g.m("MULTIPLY", g.m("SINE", g.m("MULTIPLY", g.u, 62)), .28))
            t = g.mix(fold, (.018, .115, .125), (.06, .33, .34))
            c = g.mix(g.m("COMPARE", pane, 1.0, .1), b, t)
        elif kind == "shop":                               # shelves of goods behind the glass, lit at night
            v = g.grey(g.node("ShaderNodeTexVoronoi", {"Vector": g.scale(g.uv, 7, 5), "Scale": 1.0}, distance="CHEBYCHEV").outputs["Color"])
            goods = g.mix(v, (.030, .022, .016), (.150, .105, .070))
            low = g.m("MULTIPLY", g.ramp(g.v, .20, .75, 1, 0), g.ramp(g.noise(g.uv, 3, 3), .42, .55))
            c = g.mix(low, g.mix(n, (.012, .012, .013), (.045, .038, .03)), goods)
            glow = g.mix(g.m("MULTIPLY", low, .8), g.mix(g.ramp(g.v, .1, 1.1), (.34, .20, .095), (.62, .40, .20)), g.mix(v, (.05, .03, .016), (.40, .25, .13)))
            return c, .055, .11, 1.0, glow
        else:                                              # multi-pane hangar sash
            r = g.white(g.m("FLOOR", g.m("DIVIDE", g.u, .27)), g.m("FLOOR", g.m("DIVIDE", g.v, .36)), 2.0)[0]
            c = g.mix(r, (.020, .026, .030), (.085, .10, .11))
            c = g.mix(g.ramp(g.noise(g.pos, 6, 5, .7), .5, .75, 0, .5), c, (.20, .185, .155))
            off = lambda v, n: g.m("PINGPONG", v, n / 2)     # distance to the nearest pane edge
            bar = g.m("MAXIMUM", g.m("LESS_THAN", off(g.u, .27), .015), g.m("LESS_THAN", off(g.v, .36), .015))
            return g.mix(bar, c, (.66, .66, .64)), g.m("ADD", .055, g.m("MULTIPLY", bar, .45)), .08, em
        c = g.mix(g.ramp(g.noise(g.pos, 9, 5, .7), .55, .8, 0, .16), c, (.30, .28, .24))      # dust on the panes
        return c, .055, .11, em
    return f


def paint(c, rough=.55, refl=.035, dirt=.4, metal=False):
    def f(g):
        g.bevel(.005)
        q = g.mix(g.noise(g.pos, 3, 4), tuple(v * .86 for v in c), tuple(min(1, v * 1.08) for v in c))
        q = g.mix(g.ramp(g.noise(g.pos, 8, 6, .7), .52, .78, 0, dirt), q, tuple(v * .5 for v in c))
        return q, g.lerp(g.noise(g.pos, 6, 3), rough * .85, min(1, rough * 1.2)), refl
    return f


def door(kind):
    def f(g):
        c, r, m = wood(g, (.085, .040, .031), wear=.25)
        a, b = g.m("DIVIDE", g.u, .95), g.m("DIVIDE", g.v, 2.05)
        if kind == "glass":
            e = g.m("MINIMUM", g.m("PINGPONG", a, .5), g.m("PINGPONG", b, .5))
            k = g.ramp(e, .100, .104)
            return g.mix(k, c, (.018, .024, .030)), g.lerp(k, .62, .06), g.lerp(k, .035, .11)
        e = g.m("MINIMUM", g.m("PINGPONG", g.m("MULTIPLY", a, 2), .5), g.m("PINGPONG", g.m("MULTIPLY", b, 3), .5))
        ins = g.m("SUBTRACT", g.ramp(e, .13, .17), g.ramp(e, .20, .30))
        g.bump(g.m("MULTIPLY", ins, -1), .02, 1)
        return g.mix(g.m("MULTIPLY", ins, .35), c, (.02, .012, .010)), r, m
    return f


def glaze(c):
    def f(g):
        q = g.mix(g.noise(g.pos, 5, 4), tuple(v * .6 for v in c), tuple(min(1, v * 1.5) for v in c))
        return q, .16, .06
    return f


def concrete(c=(.40, .37, .32), dirt=.5):
    def f(g):
        t = g.cc0("Concrete034", 2.5, "Color")
        q = g.mix(.8, c, g.mix(g.grey(t), (.35, .35, .35), (1.5, 1.5, 1.5)), "MULTIPLY")
        q = g.mix(g.ramp(g.noise(g.pos, 1.4, 6, .65), .45, .72, 0, dirt), q, (.20, .155, .115))
        g.bump(g.grey(t), .003, .8)
        return q, .88, .035
    return f


def board_far(g):
    """Balcony boards with their gaps painted in, for the distant version."""
    c, r, m = wood(g, (.090, .043, .032), wear=.4)
    x = g.m("PINGPONG", g.u, .1175)
    alt = g.m("MODULO", g.m("FLOOR", g.m("DIVIDE", g.m("ADD", g.u, .1175), .235)), 2.0)
    zc = g.lerp(alt, .62, .30)
    dia = g.m("ADD", g.m("DIVIDE", x, .07), g.m("DIVIDE", g.m("ABSOLUTE", g.m("SUBTRACT", g.v, zc)), .105))
    k = g.m("MAXIMUM", g.ramp(x, .010, .022, 1, 0), g.ramp(dia, .9, 1.05, 1, 0))
    return g.mix(g.m("MULTIPLY", k, .75), c, (.36, .36, .36)), r, m


def picture(name, w, h, rough=.45):
    def f(g):
        c = g.image(IMG / f"{name}.png", (w, h), clip=True)
        c = g.mix(g.ramp(g.noise(g.pos, 6, 6, .7), .55, .8, 0, .22), c, (.30, .26, .21))
        return c, rough, .04
    return f


def seams(g, x, pitch, w):
    """1 on lines spaced pitch apart, 0 elsewhere."""
    return g.ramp(g.m("PINGPONG", x, pitch / 2), .0, w, 1, 0)


def sheet_white(g, streak=.5, base=(.735, .735, .715)):
    """Old white paint on sheet metal: chalky, rain-streaked, dusty near the ground, rust at the fixings."""
    c = g.mix(g.noise(g.pos, .9, 4), tuple(v * .93 for v in base), base)
    run = g.noise(g.scale(g.pos, 7, 7, .30), 1, 5, .62)
    c = g.mix(g.ramp(run, .54, .80, 0, streak), c, (.43, .40, .35))
    c = g.mix(g.ramp(g.m("SUBTRACT", g.z, g.m("MULTIPLY", g.noise(g.pos, 1.8, 4), .9)), -.25, .75, .55, 0), c, (.42, .335, .25))
    return c


def nails(g, px, py, r=.012):
    a, b = g.m("PINGPONG", g.u, px / 2), g.m("PINGPONG", g.v, py / 2)
    return g.ramp(g.m("SQRT", g.m("ADD", g.m("MULTIPLY", a, a), g.m("MULTIPLY", b, b))), r * .6, r * 1.4, 1, 0)


def ribbed(g, mark=False, tintable=True):
    c = sheet_white(g)
    rib = seams(g, g.u, .305, .030)
    lap = seams(g, g.v, 2.44, .010)
    n = nails(g, .305, .61, .010)
    if mark:                                            # painted lettering, slightly faded
        k = g.node("ShaderNodeSeparateColor", [g.image(IMG / "hangar_gable.png", (31.15, 5.4), data=True, clip=True)])
        fade = g.ramp(g.noise(g.pos, 5, 6, .7), .50, .80, 1.0, .72)
        c = g.mix(g.m("MULTIPLY", k.outputs[0], fade), c, (.175, .020, .026))
        c = g.mix(g.m("MULTIPLY", k.outputs[1], fade), c, (.014, .034, .070))
        c = g.mix(g.m("MULTIPLY", k.outputs[2], fade), c, (.085, .085, .095))
    c = g.mix(g.m("MULTIPLY", g.ramp(g.m("PINGPONG", g.m("ADD", g.u, .035), .1525), .0, .018, 1, 0), .22), c, (.30, .28, .25))
    c = g.mix(g.m("MULTIPLY", n, g.ramp(g.noise(g.pos, 2.2, 3), .45, .60, .15, .8)), c, (.24, .115, .055))
    c = g.mix(g.m("MULTIPLY", lap, .45), c, (.30, .25, .20))
    g.bump(rib, .012, 1)
    g.bump(g.m("SUBTRACT", g.m("MULTIPLY", n, .4), lap), .004, 1)
    g.bump(g.noise(g.pos, 1.1, 3), .010, .5)
    return g.mix(1, c, g.tint, "MULTIPLY"), .58, .04


def door_sheet(g, mark=False):
    c = sheet_white(g, .30, (.755, .755, .745))
    sv, sh = seams(g, g.u, 1.55, .006), seams(g, g.v, 2.12, .006)
    s = g.m("MAXIMUM", sv, sh)
    if mark:
        k = g.node("ShaderNodeSeparateColor", [g.image(IMG / "hangar_door.png", (6.16, 6.3), data=True, clip=True)])
        c = g.mix(g.m("MULTIPLY", k.outputs[1], .93), c, (.030, .034, .042))
    c = g.mix(g.m("MULTIPLY", s, .55), c, (.33, .31, .28))
    c = g.mix(g.m("MULTIPLY", nails(g, 1.55, .305, .008), .5), c, (.32, .20, .13))
    hand = g.m("MULTIPLY", g.ramp(g.noise(g.pos, 1.6, 6, .72), .55, .74, 0, .28), g.ramp(g.v, .4, 2.6, 1, .1))
    c = g.mix(hand, c, (.36, .32, .27))
    g.bump(g.noise(g.scale(g.uv, .9, .7, 1), 1, 2, .4), .045, .6)      # oil-canned sheets
    g.bump(s, -.004, 1)
    return c, g.lerp(g.noise(g.pos, 2, 3), .40, .58), .045


def roof_white(g):
    c = g.mix(g.noise(g.pos, .5, 4), (.70, .70, .68), (.80, .80, .79))
    run = g.noise(g.scale(g.uv, 6, .35, 1), 1, 5, .65)
    c = g.mix(g.ramp(run, .52, .78, 0, .42), c, (.42, .39, .34))
    lap = seams(g, g.v, 2.75, .014)
    n = nails(g, .305, .70, .013)
    rust = g.ramp(g.noise(g.pos, 1.3, 5, .7), .56, .70)
    c = g.mix(g.m("MULTIPLY", g.m("MAXIMUM", lap, n), g.lerp(rust, .30, .9)), c, (.25, .115, .055))
    c = g.mix(g.m("MULTIPLY", rust, g.ramp(g.noise(g.scale(g.uv, 9, .9, 1), 1, 5, .7), .58, .72, 0, .55)), c, (.30, .155, .08))
    rib = seams(g, g.u, .305, .035)
    c = g.mix(g.m("MULTIPLY", g.ramp(g.m("PINGPONG", g.m("ADD", g.u, .04), .1525), .0, .022, 1, 0), .20), c, (.30, .29, .27))
    g.bump(rib, .018, 1)
    g.bump(lap, .004, 1)
    return c, .52, .045


def hangar_in(g):
    rib = seams(g, g.u, .305, .03)
    c = g.mix(g.noise(g.pos, 1.5, 5, .65), (.20, .19, .175), (.36, .345, .32))
    c = g.mix(g.ramp(g.noise(g.scale(g.pos, 5, 5, .5), 1, 5, .7), .55, .78, 0, .6), c, (.20, .11, .065))
    g.bump(rib, .012, 1)
    return g.mix(1, c, g.tint, "MULTIPLY"), .75, .10


def slab(g):
    c, r, m = concrete((.42, .40, .37), .35)(g)
    e = g.m("MINIMUM", g.m("PINGPONG", g.u, 2.3), g.m("PINGPONG", g.v, 2.3))
    c = g.mix(g.ramp(e, .0, .018, .8, 0), c, (.07, .06, .05))
    oil = g.ramp(g.noise(g.pos, .55, 6, .62), .58, .70)
    c = g.mix(g.m("MULTIPLY", oil, .75), c, (.055, .048, .042))
    return g.mix(1, c, g.tint, "MULTIPLY"), g.lerp(oil, .8, .45), .035


def glass_bright(g):
    """Daylight seen through the back window from inside the dark hangar."""
    c = g.mix(g.ramp(g.v, .3, 2.3), (.42, .50, .44), (.80, .86, .90))
    c = g.mix(g.ramp(g.noise(g.pos, 5, 5, .7), .5, .8, 0, .35), c, (.45, .42, .35))
    return c, .5, .035, .8


def shingle(c0, c1, c2):
    def f(g):
        row = g.m("DIVIDE", g.v, .143)
        k = g.m("FLOOR", row)
        x = g.m("ADD", g.m("DIVIDE", g.u, .30), g.m("MULTIPLY", g.white(k, 1.0, 0.0)[0], 7))
        r, _ = g.white(g.m("FLOOR", x), k, 4.0)
        c = g.mix(r, c0, c1)
        c = g.mix(g.ramp(g.noise(g.pos, 1.1, 5, .65), .50, .75, 0, .5), c, c2)
        edge = g.ramp(g.m("FRACT", row), .0, .16, 1, 0)
        gap = g.ramp(g.m("PINGPONG", x, .5), .0, .035, 1, 0)
        c = g.mix(g.m("MULTIPLY", g.m("MAXIMUM", edge, gap), .7), c, tuple(v * .25 for v in c0))
        c = g.mix(.5, c, g.mix(g.noise(g.pos, 60, 3, .7), (.55, .55, .55), (1.45, 1.45, 1.45)), "MULTIPLY")
        g.bump(g.m("SUBTRACT", g.m("FRACT", row), gap), -.010, 1)
        return c, .92, .03
    return f


def siding(g):
    lap = g.m("FRACT", g.m("DIVIDE", g.v, .165))
    c = g.mix(g.noise(g.pos, 1.3, 4), (.50, .455, .37), (.57, .525, .44))
    c = g.mix(g.ramp(g.noise(g.scale(g.pos, 6, 6, .4), 1, 5, .6), .56, .80, 0, .3), c, (.30, .26, .21))
    c = g.mix(g.ramp(lap, .0, .10, .7, 0), c, (.10, .085, .065))
    c = g.mix(g.ramp(g.m("SUBTRACT", g.z, g.m("MULTIPLY", g.noise(g.pos, 2.2, 4), .5)), -.1, .4, .5, 0), c, (.33, .26, .19))
    g.bump(lap, -.016, 1)
    return g.mix(1, c, g.tint, "MULTIPLY"), .78, .035


def louvre(g):
    f = g.m("FRACT", g.m("DIVIDE", g.v, .09))
    c = g.mix(g.ramp(f, .1, .9), (.05, .05, .048), (.42, .43, .42))
    g.bump(f, .03, 1)
    return c, .55, .2


def roller(g):
    f = g.m("FRACT", g.m("DIVIDE", g.v, .075))
    c = g.mix(g.noise(g.pos, 2, 4), (.48, .475, .45), (.60, .595, .57))
    c = g.mix(g.ramp(g.m("PINGPONG", f, .5), .0, .16, .6, 0), c, (.16, .15, .14))
    g.bump(g.m("PINGPONG", f, .5), .02, 1)
    return c, .5, .08


def tank_green(g):
    c = g.mix(g.noise(g.pos, .8, 5), (.060, .105, .080), (.105, .160, .125))
    run = g.noise(g.scale(g.pos, 4.5, 4.5, .16), 1, 6, .65)
    c = g.mix(g.ramp(run, .50, .74, 0, .65), c, (.030, .046, .038))
    c = g.mix(g.ramp(g.noise(g.scale(g.pos, 9, 9, .25), 1, 5, .7), .60, .80, 0, .45), c, (.20, .245, .205))
    c = g.mix(g.ramp(g.noise(g.pos, 1.7, 6, .75), .66, .74, 0, .8), c, (.17, .085, .045))
    s = g.m("MAXIMUM", seams(g, g.v, 1.75, .012), seams(g, g.u, 2.9, .010))
    c = g.mix(g.m("MULTIPLY", s, .5), c, (.025, .035, .03))
    g.bump(s, .006, 1)
    return c, g.lerp(g.noise(g.pos, 2, 3), .42, .65), .05


def bare_wood(g):
    return wood(g, (.255, .225, .185), (.38, .35, .305), .7)


def stone_loose(g):
    c = g.mix(g.noise(g.pos, 1.7, 2), (.20, .16, .12), (.42, .36, .285))
    c = g.mix(.7, c, g.mix(g.noise(g.pos, 22, 6, .7), (.5, .5, .5), (1.5, 1.45, 1.4)), "MULTIPLY")
    g.bump(g.noise(g.pos, 14, 5, .65), .02, 1)
    return c, .92, .03


def lens(c):
    def f(g):
        return g.mix(g.m("PINGPONG", g.m("MULTIPLY", g.v, 60), .5), tuple(v * .6 for v in c), c), .12, .12
    return f


def lamp(g):
    return (.86, .78, .62), .3, .04, 14.0


RECIPES = {
    "stucco": stucco, "stucco_lump": lambda g: stucco(g, True), "wood": wood,
    "wood_under": lambda g: wood(g, (.050, .026, .020), (.09, .06, .048), .3, plank=.16),
    "board": lambda g: wood(g, (.098, .046, .034), (.18, .115, .095), .55),
    "board_deck": lambda g: wood(g, (.10, .062, .048), (.20, .155, .13), .8, plank=.15), "board_far": board_far,
    "tile": tile, "tile_far": tile_far, "tile_pan": tile_pan, "tile_end": tile_end, "tile_floor": tile_floor, "stone": stone,
    "glass_dark": glass("dark"), "glass_sky": glass("sky"), "glass_blind": glass("blind"), "glass_shop": glass("shop"), "glass_grid": glass("grid"),
    "door": door("plain"), "door_panel": door("panel"), "door_glass": door("glass"),
    "white_paint": paint((.70, .68, .63), .5), "metal": paint((.42, .43, .43), .42, .45, .3), "metal_dark": paint((.030, .029, .028), .5, .06, .2),
    "dark": paint((.010, .009, .008), .9, .02, 0), "bin": paint((.20, .205, .20), .6), "soil": paint((.085, .055, .038), .95),
    "sign_blue": paint((.035, .085, .26), .4), "glaze_blue": glaze((.010, .052, .30)), "glaze_yellow": glaze((.50, .30, .025)),
    "glaze_red": glaze((.115, .022, .016)), "gable": lambda g: ribbed(g, True), "ribbed": ribbed, "door_sheet": door_sheet, "door_mark": lambda g: door_sheet(g, True), "roof_white": roof_white,
    "hangar_in": hangar_in, "slab": slab, "glass_bright": glass_bright, "shingle": shingle((.155, .098, .066), (.255, .170, .115), (.33, .25, .185)),
    "roof_tan": shingle((.20, .155, .115), (.29, .235, .18), (.36, .31, .25)), "siding": siding, "louvre": louvre, "roller": roller, "tank_green": tank_green,
    "bare_wood": bare_wood, "stone_loose": stone_loose, "lens_clear": lens((.72, .78, .80)), "lens_amber": lens((.72, .30, .02)), "lens_red": lens((.55, .02, .015)), "lens_green": lens((.01, .34, .10)),
    "marker_yellow": paint((.60, .36, .025), .5), "marker_orange": paint((.62, .125, .030), .5), "planter": paint((.42, .115, .12), .7), "brass": paint((.55, .38, .12), .3, .75, .15),
    "foundation": concrete(), "concrete": concrete((.46, .44, .40), .35), "lamp": lamp,
}


def make(name, cc0, img):
    """Create the Blender material and return it with its channel sockets."""
    global CC0, IMG
    CC0, IMG = Path(cc0), Path(img)
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    g = G(mat.node_tree)
    if name.startswith("img:"):
        _, n, w, h = name.split(":")
        r = picture(n, float(w), float(h))(g)
    else:
        r = RECIPES[name](g)
    col, rough, refl = r[:3]
    emit = r[3] if len(r) > 3 else 0.0
    b = g.node("ShaderNodeBsdfPrincipled")
    g.put(b.inputs["Base Color"], col)
    g.put(b.inputs["Roughness"], rough)
    g.put(b.inputs["Metallic"], 0.0 if not isinstance(refl, float) or refl < .3 else .8)
    if g.nrm is not None:
        g.l.new(g.nrm, b.inputs["Normal"])
    g.put(b.inputs["Emission Color"], r[4] if len(r) > 4 else col)
    e = emit if isinstance(emit, float) else 0.0
    b.inputs["Emission Strength"].default_value = 0.0
    out = g.node("ShaderNodeOutputMaterial")
    out.name = "OUT"
    g.l.new(b.outputs[0], out.inputs[0])
    b.name = "BSDF"
    ec = g.node("ShaderNodeEmission")
    ec.name = "E_COLOR"
    g.put(ec.inputs[0], col if isinstance(col, bpy.types.NodeSocket) else tuple(col))
    cc = g.node("ShaderNodeCombineColor", [rough, refl, 0.0 if name in NO_AO else 1.0])
    em = g.node("ShaderNodeEmission")
    em.name = "E_PBR"
    g.l.new(cc.outputs[0], em.inputs[0])
    return mat, e

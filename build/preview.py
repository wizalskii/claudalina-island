"""Render the finished pack in Blender from the exported files themselves.

    blender -b --factory-startup -P build/preview.py -- SCENE.json OUTDIR "name:ex,ey,ez:tx,ty,tz:fov" ...

SCENE.json: {"objects": [{"file", "e", "n", "z", "hdg"}], "ground": [{"npz", "texture", "normal", "alpha", "scale"}],
             "sun": [elevation, azimuth], "night": false, "size": [w, h], "xplane": true}
"xplane" shows daylight as bright as the simulator does, see xplane() below.
Back faces are drawn as holes, as in X-Plane. Eye and target are E, N, height.
"""
import json
import math
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).parent))
import obj8

A = sys.argv[sys.argv.index("--") + 1:]
SC, OUT = json.loads(Path(A[0]).read_text()), Path(A[1])
T0 = time.time()
bpy.ops.wm.read_factory_settings(use_empty=True)
S = bpy.context.scene
S.render.engine = "CYCLES"
p = bpy.context.preferences.addons["cycles"].preferences
for t in ("HIP", "OPTIX", "CUDA", "ONEAPI", "METAL"):
    try:
        p.compute_device_type = t
        p.get_devices()
        d = [x for x in p.devices if x.type == t]
        if d:
            big = max(d, key=lambda x: ("RX" in x.name) + ("RTX" in x.name))
            for x in p.devices:
                x.use = x == big
            S.cycles.device = "GPU"
            break
    except Exception:
        pass
NIGHT = SC.get("night", False)


def material(name, tex, nml=None, lit=None, alpha=False, cull=True, norm_scale=1.0, extend="REPEAT", lum=1.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    n, l = m.node_tree.nodes, m.node_tree.links
    b = n.get("Principled BSDF")
    out = n.get("Material Output")
    def img(path, data):
        i = n.new("ShaderNodeTexImage")
        i.image = bpy.data.images.load(str(path), check_existing=True)
        i.image.colorspace_settings.name = "Non-Color" if data else "sRGB"
        i.image.alpha_mode = "CHANNEL_PACKED"
        i.extension = extend
        return i
    c = img(tex, False)
    l.new(c.outputs[0], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = .9
    b.inputs["Specular IOR Level"].default_value = .3
    if nml:
        k = img(nml, True)
        sep = n.new("ShaderNodeSeparateColor")
        l.new(k.outputs[0], sep.inputs[0])
        cmb = n.new("ShaderNodeCombineColor")
        l.new(sep.outputs[0], cmb.inputs[0])
        l.new(sep.outputs[1], cmb.inputs[1])
        cmb.inputs[2].default_value = 1.0
        nm = n.new("ShaderNodeNormalMap")
        nm.inputs["Strength"].default_value = norm_scale
        l.new(cmb.outputs[0], nm.inputs["Color"])
        l.new(nm.outputs[0], b.inputs["Normal"])
        r = n.new("ShaderNodeMath")
        r.operation = "SUBTRACT"
        r.inputs[0].default_value = 1.0
        l.new(k.outputs[1], r.inputs[1])
        l.new(r.outputs[0], b.inputs["Roughness"])
    if lit and NIGHT:
        g = img(lit, False)
        l.new(g.outputs[0], b.inputs["Emission Color"])
        b.inputs["Emission Strength"].default_value = lum
    if alpha:
        l.new(c.outputs[1], b.inputs["Alpha"])
    if cull:
        mix, tr, geo = n.new("ShaderNodeMixShader"), n.new("ShaderNodeBsdfTransparent"), n.new("ShaderNodeNewGeometry")
        l.new(geo.outputs["Backfacing"], mix.inputs[0])
        l.new(b.outputs[0], mix.inputs[1])
        l.new(tr.outputs[0], mix.inputs[2])
        l.new(mix.outputs[0], out.inputs[0])
    return m


def mesh(name, pos, tri, uv, nrm=None, mat=None):
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(pos))
    me.vertices.foreach_set("co", np.asarray(pos, np.float32).ravel())
    n = len(tri)
    me.loops.add(n * 3)
    me.loops.foreach_set("vertex_index", np.asarray(tri, np.int32).ravel())
    me.polygons.add(n)
    me.polygons.foreach_set("loop_start", np.arange(0, n * 3, 3, dtype=np.int32))
    me.update(calc_edges=True)
    u = me.uv_layers.new(name="uv")
    u.data.foreach_set("uv", np.asarray(uv, np.float32)[np.asarray(tri).ravel()].ravel())
    if nrm is not None:
        me.polygons.foreach_set("use_smooth", np.ones(n, bool))
        me.normals_split_custom_set(np.asarray(nrm, np.float32)[np.asarray(tri).ravel()])
    if mat:
        me.materials.append(mat)
    return me


# X-Plane's named runway lights as small glowing half or full spheres, enlarged with distance so that they stay visible
NAMED = {"edge_mirl_omni_w": ((1, .80, .55), 0), "thresh_mirl_g": ((.08, 1, .35), -1), "thresh_mirl_r_rev": ((1, .04, .02), 1)}
EYE = [float(q) for q in A[2].split(":")[1].split(",")] if len(A) > 2 else (0, 0, 0)


def bulb(w, b, o):
    (color, side), (x, y, z) = NAMED[w[1]], map(float, w[2:5])
    r = max(.05, .0011 * math.dist(EYE, (o["e"], o["n"], o["z"])))
    m = bpy.data.materials.get(w[1]) or bpy.data.materials.new(w[1])
    m.use_nodes = True
    s = m.node_tree.nodes["Principled BSDF"]
    s.inputs["Base Color"].default_value, s.inputs["Emission Color"].default_value, s.inputs["Emission Strength"].default_value = (0, 0, 0, 1), (*color, 1), 9
    u, v = np.meshgrid(np.linspace(0, math.pi if side else 2 * math.pi, 9), np.linspace(-math.pi / 2, math.pi / 2, 7), indexing="ij")
    p = np.stack([r * np.cos(v) * np.cos(u), r * np.cos(v) * np.sin(u) * (side or 1), r * np.sin(v)], -1).reshape(-1, 3) + (x, -z, y)
    q = [(i * 7 + j, i * 7 + 7 + j, i * 7 + 8 + j, i * 7 + 1 + j) for i in range(8) for j in range(6)]
    me = bpy.data.meshes.new("bulb")
    me.from_pydata(p.tolist(), [], q)
    me.materials.append(m)
    k = bpy.data.objects.new("bulb", me)
    k.location, k.rotation_euler = b.location, b.rotation_euler
    bpy.context.collection.objects.link(k)


cache, mats = {}, {}
for o in SC["objects"]:
    f = Path(o["file"])
    lod = o.get("lod", 0)
    if (f, lod) not in cache:
        head, vt, lods, other = obj8.read(f)
        tri = lods[min(lod, len(lods) - 1)][1][:, ::-1]
        tex = f.parent / head["TEXTURE"][0][0]
        if tex not in mats:
            mats[tex] = material(tex.stem, tex, f.parent / head["TEXTURE_NORMAL"][0][-1], f.parent / head["TEXTURE_LIT"][0][-1], lum=float(head["GLOBAL_luminance"][0][0]) / 60)
        P = np.column_stack([vt[:, 0], -vt[:, 2], vt[:, 1]])
        N = np.column_stack([vt[:, 3], -vt[:, 5], vt[:, 4]])
        cache[f, lod] = (mesh(f.stem, P, tri, vt[:, 6:8], N, mats[tex]), other)
    me, other = cache[f, lod]
    b = bpy.data.objects.new(f.stem, me)
    b.location = (o["e"], o["n"], o["z"])
    b.rotation_euler = (0, 0, -math.radians(o.get("hdg", 0)))
    bpy.context.collection.objects.link(b)
    if NIGHT:
        for w in {tuple(w) for w in other if w[0] == "LIGHT_NAMED"}:
            bulb(w, b, o)
        for w in other:
            if w[0] == "LIGHT_PARAM" and "_sp" in w[1]:
                x, y, z, r, g, bb, a, cd, dx, dy, dz, wd = map(float, w[2:14])
                li = bpy.data.lights.new("l", "SPOT")
                li.energy, li.color, li.shadow_soft_size = cd * .10, (r, g, bb), .08
                li.spot_size, li.spot_blend = 2 * math.acos(max(-1, min(1, wd))), .5
                q = bpy.data.objects.new("l", li)
                q.location = Vector((x, -z, y)) + b.location
                q.rotation_euler = (-Vector((dx, -dz, dy))).to_track_quat("Z", "Y").to_euler()
                bpy.context.collection.objects.link(q)

for i, g in enumerate(SC.get("ground", [])):
    d = np.load(g["npz"])
    m = material(f"ground{i}", g["texture"], g.get("normal"), None, g.get("alpha", False), cull=False, norm_scale=g.get("strength", 1.0), extend="EXTEND" if g.get("clip") else "REPEAT")
    b = bpy.data.objects.new(f"ground{i}", mesh(f"ground{i}", d["pos"], d["tri"], d["uv"], None, m))
    bpy.context.collection.objects.link(b)
if not SC.get("ground"):
    m = bpy.data.materials.new("plain")
    m.use_nodes = True
    m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (.32, .27, .21, 1)
    m.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = .95
    g = 3000
    b = bpy.data.objects.new("plain", mesh("plain", [(-g, -g, 0), (g, -g, 0), (g, g, 0), (-g, g, 0)], [(0, 1, 2), (0, 2, 3)], [(0, 0)] * 4, None, m))
    bpy.context.collection.objects.link(b)

S.world = bpy.data.worlds.new("w")
S.world.use_nodes = True
n = S.world.node_tree
bg = n.nodes.get("Background")
el, az = (math.radians(v) for v in SC.get("sun", [48, 215]))
if NIGHT:
    bg.inputs[0].default_value = (.012, .018, .035, 1)
    bg.inputs[1].default_value = .35
else:
    sky = n.nodes.new("ShaderNodeTexSky")
    sky.sky_type = "MULTIPLE_SCATTERING"
    sky.sun_elevation, sky.sun_rotation, sky.sun_disc = el, az, False
    n.links.new(sky.outputs[0], bg.inputs[0])
    bg.inputs[1].default_value = .14
    s = bpy.data.lights.new("sun", "SUN")
    s.energy, s.angle, s.color = 4.4, .0093, (1, .95, .87)
    o = bpy.data.objects.new("sun", s)
    o.rotation_euler = Vector((math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el))).to_track_quat("Z", "Y").to_euler()
    bpy.context.collection.objects.link(o)


def xplane(exr, png):
    """X-Plane's daylight exposure, measured by laying a screenshot of RWY 22 over the texture it shows (linear values, 1 - exp(-SEEN))."""
    i = bpy.data.images.load(str(exr))
    w, h = i.size
    v = np.empty(w * h * 4, np.float32)
    i.pixels.foreach_get(v)
    v = 1 - np.exp(-np.interp(v * SC.get("gain", GAIN), REFLECTS, SEEN))
    v = np.where(v < .0031308, v * 12.92, 1.055 * np.maximum(v, 1e-6) ** (1 / 2.4) - .055)
    v[3::4] = 1
    o = bpy.data.images.new("shown", w, h)
    o.pixels.foreach_set(v.astype(np.float32))
    o.filepath_raw, o.file_format = str(png), "PNG"
    o.save()
    Path(exr).unlink()


GAIN = .72                                               # light reaching the camera from a sunlit surface, to its reflectance
REFLECTS = (0, .146, .176, .232, .290, .367, .460, .572, 1)
SEEN = (0, .81, 1.00, 1.27, 1.51, 1.77, 2.00, 2.22, 2.9)
XP = SC.get("xplane", False)
if XP:
    S.render.image_settings.file_format = "OPEN_EXR"
S.view_settings.view_transform = "AgX"
S.view_settings.look = "AgX - Medium High Contrast"
S.view_settings.exposure = SC.get("exposure", 0.0)
S.cycles.samples, S.cycles.use_denoising, S.cycles.max_bounces, S.cycles.transparent_max_bounces = SC.get("samples", 48), True, 4, 24
S.render.resolution_x, S.render.resolution_y = SC.get("size", [1500, 900])
print("LOADED %.0fs" % (time.time() - T0), flush=True)
for v in A[2:]:
    nm, e, t, f = v.split(":")
    cam = bpy.data.cameras.new(nm)
    cam.angle, cam.clip_end = math.radians(float(f)), 20000
    c = bpy.data.objects.new(nm, cam)
    bpy.context.collection.objects.link(c)
    e, t = Vector([float(q) for q in e.split(",")]), Vector([float(q) for q in t.split(",")])
    c.location, c.rotation_euler = e, (e - t).to_track_quat("Z", "Y").to_euler()
    S.camera = c
    S.render.filepath = str(OUT / f"{nm}.{'exr' if XP else 'png'}")
    bpy.ops.render.render(write_still=True)
    if XP:
        xplane(OUT / f"{nm}.exr", OUT / f"{nm}.png")
    print("VIEW", nm, "%.0fs" % (time.time() - T0), flush=True)

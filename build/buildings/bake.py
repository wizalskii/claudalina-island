"""Run inside Blender: load a kit export, then preview it or bake its texture channels.

    blender -b --factory-startup -P bake.py -- MODEL.npz OUTDIR CC0DIR IMGDIR bake  SIZE [passes]
    blender -b --factory-startup -P bake.py -- MODEL.npz OUTDIR CC0DIR IMGDIR view  "name:ex,ey,ez:tx,ty,tz:fov" ...
"""
import math
import sys
import time
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import materials

A = sys.argv[sys.argv.index("--") + 1:]
NPZ, OUT, CC0, IMG, MODE = Path(A[0]), Path(A[1]), A[2], A[3], A[4]
T0 = time.time()
D = dict(np.load(NPZ, allow_pickle=True))
MATS = [str(x) for x in D["mats"]]


def gpu():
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
                bpy.context.scene.cycles.device = "GPU"
                return
        except Exception:
            pass


def mesh(name, m, mats):
    pos, n = D["pos"][m].reshape(-1, 3), int(m.sum())
    me = bpy.data.meshes.new(name)
    me.vertices.add(n * 3)
    me.vertices.foreach_set("co", pos.astype(np.float32).ravel())
    me.loops.add(n * 3)
    me.loops.foreach_set("vertex_index", np.arange(n * 3, dtype=np.int32))
    me.polygons.add(n)
    me.polygons.foreach_set("loop_start", np.arange(0, n * 3, 3, dtype=np.int32))
    me.update(calc_edges=True)
    for x in mats:
        me.materials.append(x)
    me.polygons.foreach_set("material_index", D["mat"][m].astype(np.int32))
    me.polygons.foreach_set("use_smooth", np.ones(n, bool))
    for nm, key in (("metric", "uv"), ("atlas", "auv")):
        l = me.uv_layers.new(name=nm)
        l.data.foreach_set("uv", D[key][m].reshape(-1, 2).astype(np.float32).ravel())
    a = me.attributes.new("rnd", "FLOAT", "FACE")
    a.data.foreach_set("value", D["rnd"][m].astype(np.float32))
    a = me.attributes.new("tint", "FLOAT_COLOR", "FACE")
    a.data.foreach_set("color", np.column_stack([D["tint"][m], np.ones(n)]).astype(np.float32).ravel())
    me.normals_split_custom_set(D["nrm"][m].reshape(-1, 3).astype(np.float32))
    o = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(o)
    return o


bpy.ops.wm.read_factory_settings(use_empty=True)
S = bpy.context.scene
S.render.engine = "CYCLES"
gpu()
S.world = bpy.data.worlds.new("w")
S.world.use_nodes = True
made = [materials.make(n, CC0, IMG) for n in MATS]
mats, glow = [m for m, _ in made], [e for _, e in made]


def ground(z, col=(.30, .26, .21), size=2500):
    me = bpy.data.meshes.new("ground")
    c = D["centre"]
    me.from_pydata([(c[0] + x * size, c[1] + y * size, z) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))], [], [(0, 1, 2, 3)])
    o = bpy.data.objects.new("ground", me)
    m = bpy.data.materials.new("ground")
    m.use_nodes = True
    b = m.node_tree.nodes.get("Principled BSDF")
    b.inputs["Base Color"].default_value = (*col, 1)
    b.inputs["Roughness"].default_value = .95
    me.materials.append(m)
    bpy.context.collection.objects.link(o)
    return o


near, bake, exp = (D["lod"] & 1) > 0, D["bake"], D["export"]

if MODE == "view":
    o = mesh("near", near & exp, mats)
    ground(float(D["ground"]))
    n = S.world.node_tree
    sky = n.nodes.new("ShaderNodeTexSky")
    try:
        sky.sky_type = "MULTIPLE_SCATTERING"
    except Exception:
        pass
    el, az = math.radians(float(D.get("sun_el", 48))), math.radians(float(D.get("sun_az", 215)))
    for k, v in (("sun_elevation", el), ("sun_rotation", az), ("sun_disc", False)):
        if hasattr(sky, k):
            setattr(sky, k, v)
    bg = n.nodes.get("Background") or n.nodes.new("ShaderNodeBackground")
    n.links.new(sky.outputs[0], bg.inputs[0])
    bg.inputs[1].default_value = .16
    s = bpy.data.lights.new("sun", "SUN")
    s.energy, s.angle, s.color = 4.2, .0093, (1, .95, .87)
    so = bpy.data.objects.new("sun", s)
    from mathutils import Vector
    d = Vector((math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el)))
    so.rotation_euler = d.to_track_quat("Z", "Y").to_euler()
    bpy.context.collection.objects.link(so)
    S.view_settings.view_transform = "AgX"
    S.view_settings.look = "AgX - Medium High Contrast"
    S.cycles.samples, S.cycles.use_denoising = 48, True
    S.render.resolution_x, S.render.resolution_y = 1400, 860
    S.cycles.max_bounces = 5
    for v in A[5:]:
        nm, e, t, f = v.split(":")
        cam = bpy.data.cameras.new(nm)
        cam.angle = math.radians(float(f))
        cam.clip_end = 3000
        c = bpy.data.objects.new(nm, cam)
        bpy.context.collection.objects.link(c)
        e, t = Vector([float(q) for q in e.split(",")]), Vector([float(q) for q in t.split(",")])
        c.location = e
        c.rotation_euler = (e - t).to_track_quat("Z", "Y").to_euler()
        S.camera = c
        S.render.filepath = str(OUT / f"{nm}.png")
        bpy.ops.render.render(write_still=True)
        print("VIEW", nm, "%.0fs" % (time.time() - T0), flush=True)
else:
    size = int(A[5])
    passes = A[6].split(",") if len(A) > 6 else ["color", "pbr", "normal", "ao", "lit"]
    objA = mesh("A", bake & (near | (D["lod"] == 0)), mats)
    mB, mC = bake & ~near & (D["lod"] > 0), exp & ~bake & near
    objB = mesh("B", mB, mats) if mB.any() else None
    objC = mesh("C", mC, mats) if mC.any() else None
    gr = ground(float(D["ground"]))
    bs = S.render.bake
    bs.margin, bs.use_clear, bs.target = 3, False, "IMAGE_TEXTURES"
    try:
        bs.margin_type = "EXTEND"
    except Exception:
        pass
    S.world.light_settings.distance = 2.5
    S.world.node_tree.nodes["Background"].inputs[1].default_value = 0 if "lit" in passes and len(passes) == 1 else 1
    spp = {"color": 8, "pbr": 4, "normal": 12, "ao": 96, "lit": 220}
    for p in passes:
        q = size if p != "lit" else size // 2
        im = bpy.data.images.new(p, q, q, alpha=True)
        im.colorspace_settings.name = "sRGB" if p in ("color", "lit") else "Non-Color"
        im.generated_color = (.5, .5, 1, 0) if p == "normal" else (0, 0, 0, 0)
        for m in mats:
            nt = m.node_tree
            t = nt.nodes.get("TARGET") or nt.nodes.new("ShaderNodeTexImage")
            t.name = "TARGET"
            t.image = im
            nt.nodes.active = t
            src = {"color": "E_COLOR", "pbr": "E_PBR"}.get(p, "BSDF")
            nt.links.new(nt.nodes[src].outputs[0], nt.nodes["OUT"].inputs[0])
        if p == "lit":
            for m, e in zip(mats, glow):
                m.node_tree.nodes["BSDF"].inputs["Emission Strength"].default_value = e * (.55 if e < 2 else 1)
            S.world.node_tree.nodes["Background"].inputs[1].default_value = 0
            for x, y, z, w, c, _ in D["lights"]:
                l = bpy.data.lights.new("l", "POINT")
                l.energy, l.color, l.shadow_soft_size = float(w), tuple(c), .07
                lo = bpy.data.objects.new("l", l)
                lo.location = (float(x), float(y), float(z))
                bpy.context.collection.objects.link(lo)
            S.cycles.max_bounces = 3
        S.cycles.samples = spp[p]
        for o in filter(None, (objA, objB)):
            for h in (objA, objB, objC):
                if h:
                    h.hide_render = (h is not o) and (o is objB or h is objB)
                    h.select_set(h is o)
            o.data.uv_layers["atlas"].active = True
            bpy.context.view_layer.objects.active = o
            kind = {"color": "EMIT", "pbr": "EMIT", "normal": "NORMAL", "ao": "AO", "lit": "COMBINED"}[p]
            if p == "lit":
                bs.use_pass_direct = bs.use_pass_indirect = bs.use_pass_diffuse = bs.use_pass_emit = True
                bs.use_pass_glossy = bs.use_pass_transmission = False
            bpy.ops.object.bake(type=kind)
        im.filepath_raw = str(OUT / f"{NPZ.stem}_{p}.png")
        im.file_format = "PNG"
        im.save()
        print("BAKED", p, q, "%.0fs" % (time.time() - T0), flush=True)

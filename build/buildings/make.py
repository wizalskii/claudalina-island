"""Build one set of models and save them for Blender and for the exporter.

    python build/buildings/make.py terminal|hangar|outbuildings WORKDIR
"""
import importlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

SIZES = {"terminal": 4096, "tower": 4096, "hangar": 4096, "outbuildings": 4096}


def save(name, kit, work, size):
    A = kit.arrays()
    n = np.cross(A["pos"][:, 1] - A["pos"][:, 0], A["pos"][:, 2] - A["pos"][:, 0])
    area = np.linalg.norm(n, axis=1) / 2
    keep = area > 1e-8
    A = {k: v[keep] for k, v in A.items()}
    wrong = (np.einsum("ij,ij->i", n[keep], A["nrm"].mean(1)) < -1e-7) & A["export"]
    pk = kit.pack(size)
    A["auv"] = kit.atlas_uv(A, pk)
    ex = A["export"]
    shared = np.unique(A["isl"][ex & ~A["bake"]])         # texture used by copies in several places
    q = A["auv"][A["bake"] & np.isin(A["isl"], shared)]
    rect = [np.r_[q[A["isl"][A["bake"] & np.isin(A["isl"], shared)] == i].reshape(-1, 2).min(0), q[A["isl"][A["bake"] & np.isin(A["isl"], shared)] == i].reshape(-1, 2).max(0)] for i in shared]
    np.save(work / f"{name}_shared.npy", np.array(rect) if rect else np.zeros((0, 4)))
    P = A["pos"][ex].reshape(-1, 3)
    groups = getattr(kit, "groups", {})
    np.savez(work / f"{name}.npz", mats=np.array(kit.mats), lights=np.array(kit.lights, object), centre=P.mean(0), ground=0.0, groups=json.dumps(groups), **A)
    I = np.array(kit.isl)
    wh = np.maximum(I[:, 2:4] - I[:, :2], 0) * (I[:, :1] < 1e8)
    fill = (wh.prod(1) * (I[:, 4] * pk["scale"]) ** 2).sum() / size ** 2
    print(f"{name}: triangles {[int((ex & ((A['lod'] & b) > 0)).sum()) for b in (1, 2, 4)]} islands {len(I)} "
          f"{pk['scale']:.0f} px/m, atlas {fill:.0%} full, inside-out {int(wrong.sum())}, "
          f"uv {A['auv'][A['bake']].min():.3f}..{A['auv'][A['bake']].max():.3f}, size {np.ptp(P, 0).round(1).tolist()}")
    if wrong.any():
        print("  inside-out by material:", {kit.mats[m]: int(c) for m, c in zip(*np.unique(A["mat"][wrong], return_counts=True))})


if __name__ == "__main__":
    work = Path(sys.argv[2])
    for name, kit in importlib.import_module(sys.argv[1]).build().items():
        save(name, kit, work, SIZES.get(name, 2048))

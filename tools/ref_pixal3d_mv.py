#!/usr/bin/env python3
"""Golden projections for Pixal3D's multi-view cameras (src/test_pixal3d.cpp, kMvGolden).

Runs upstream's OWN code -- project_points_to_image_batch, ProjGrid(MV) and
compute_relative_calc_mat, lifted out of image_conditioned_proj.py so its heavy imports are not
needed -- and prints the pixel each grid cell lands on.

    uv run --no-project --with torch --with pillow python tools/ref_pixal3d_mv.py \
        <Pixal3D>/pixal3d/trainers/flow_matching/mixins/image_conditioned_proj.py \
        <Pixal3D>/assets/mv_images/example/transforms.json
"""
import ast, json, math, sys
from typing import *
import torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image

NAMES = {"project_points_to_image_batch", "sample_features", "ProjGrid", "ProjGridMV",
         "compute_relative_calc_mat"}
src = open(sys.argv[1]).read()
ns = dict(globals())
for node in ast.parse(src).body:
    if getattr(node, "name", None) in NAMES:
        exec(compile(ast.Module([node], []), sys.argv[1], "exec"), ns)
meta = json.load(open(sys.argv[2]))
example = ([fr["transform_matrix"] for fr in meta["frames"]],
           [meta["camera_angle_x"]] * len(meta["frames"]), meta["mesh_scale"])


def orbit(az, el, d):
    a, e = math.radians(az), math.radians(el)
    back = torch.tensor([math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)])
    right = torch.tensor([math.cos(a), math.sin(a), 0.0])
    up = torch.linalg.cross(back, right)
    m = torch.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = right, up, back, back * d
    return m.tolist()


# Rig 1: main view off the front, elevations, per-view distances and FOVs, mesh_scale != 1.
odd = ([orbit(20, 10, 2.5), orbit(110, -25, 3.0), orbit(250, 90, 2.0)], [0.5, 0.4, 0.8], 1.25)

for r, (c2w, fov, scale) in enumerate((example, odd)):
    T = torch.tensor(c2w, dtype=torch.float32)[None]
    dist = T[:, :, :3, 3].norm(dim=-1)
    for R, res in ((16, 512), (64, 1024)):
        grid = ns["ProjGridMV"](grid_resolution=R, image_resolution=res)
        calc = ns["compute_relative_calc_mat"](T, dist, grid.front_view_transform_matrix)[0]
        for v in range(T.shape[1]):
            pts = grid.grid_points[None] / scale / 2
            px, _, _ = ns["project_points_to_image_batch"](
                pts.double(), calc[v:v + 1].double(), torch.tensor([fov[v]], dtype=torch.float64), res)
            for tok in (0, 1, R, R * R, R ** 3 // 2 + R // 2 + 3, R ** 3 - 1):
                x, y = px[0, tok].tolist()
                print(f"    {{ {r}, {v}, {R:2d}, {res:4d}, {tok:6d}, {x:12.6f}, {y:12.6f} }},")

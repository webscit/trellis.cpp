# 35 — Pixal3D multi-view

Status: done for the CLI and the server. Studio has no Pixal3D selector, so nothing there.

Port of upstream's multi-view inference (TencentARC/Pixal3D commit `f7cf3842`:
`inference_mv.py`, `Pixal3DMVImageTo3DPipeline`, `DinoV3ProjMultiViewFeatureExtractor`,
`multiview_fusion = "average"`). User documentation: [`docs/pixal3d/README.md`](../pixal3d/README.md#multi-view).

## Method

Spec 30 blends one flow forward per view, because TRELLIS.2 has no pose input. Pixal3D has one: its
conditioning samples the image where each grid cell projects. So several views need no blend:

```
calc_i = F(d_0) · inv(C_0) · C_i          C_i: camera-to-world of view i; F: canonical front view
proj   = mean_i  sample(features_i, project(grid, inv(calc_i), fov_i))
global = mean_i  (cls + registers)_i
```

`calc_0 == F(d_0)` always, so view 0 projects like the single-view camera wherever it stands. If it
is not the front view the model comes out posed in view 0's frame; both upstream and we warn.
Samplers, guidance, the zero negative branch, the DiT and the decoders do not change. A stage costs
the same forwards for any number of views. Views are accumulated in place: one projection plus the
sum are alive at a time.

The four flows are separate checkpoints (`ckpts/*_mv`, identical configs) and are stored as
`pixal3d_mv_*.gguf`. They are used for two or more views, or for `--transforms` with any number. A
missing file is an error raised before any model loads, never a fallback to the single-view flows.

## Framing

Upstream never crops: the images' framing has to be the one the cameras describe. Our single-view
path crops each image to its own box, which would give every view a different scale. So:

| input | crop | cameras |
|---|---|---|
| `--view`, `--mv-framing shared` (default) | each view centred on its own box, all with the largest view's crop side | orbit, `--fov`, distance 1.1 × closed form |
| `--view`, `--mv-framing source` | none | same |
| `--transforms` | none | from the file |

The factor 1.1 comes from upstream's example rig: 20° and distance 3.1192, where the closed form
(cube edge on the image border) gives 2.8357. It is the same 10 % margin our crop leaves; the widest
view of the example spans 0.914 of the frame, against 1/1.1 = 0.909. `--view` at 0/90/180/270 and
the default FOV therefore gives upstream's example `transforms.json` to 1e-7.

Shared framing is an approximation: it centres each view on its own 2-D box, while the cameras all
look at one 3-D point. The two agree for level views 90° apart; for oblique views of a lopsided
object the views shift slightly against each other. Only the 0/90/180/270 case was measured. With
known cameras, `--transforms` has no such error.

Non-square, uncropped images are padded to a square about their centre, and the horizontal FOV is
widened to match. Upstream stretches them, which its projection does not account for.

## Differences from upstream

- Resizing: `stb_image_resize` on premultiplied pixels, not PIL Lanczos before premultiplying (as in
  the single-view path).
- At most 12 views (`kMaxViews`).
- The angle interface, the shared framing and the padding are ours.

## Tests

- `trellis-test-pixal3d`: 84 projections against upstream's own code (`tools/ref_pixal3d_mv.py` runs
  `ProjGridMV` / `compute_relative_calc_mat` under torch) for the example rig and for an off-front
  main view with elevations, per-view FOVs and `mesh_scale` 1.25: worst 1.5e-4 px. Also the
  `--view` orbit against the example file, view 0 against the single-view camera, the fusion mean,
  and malformed `transforms.json` files.
- `trellis-test-multiview`: option rules (accepted lists, every rejected combination).
- Server requests: accepted forms, frame count and order mismatches, conflicting fields.

Measured on CUDA (Jetson Thor), upstream's four-view example, seed 1, res 512, geometry only.
Silhouette IoU of the generated mesh, projected through upstream's cameras, against the images' alpha:

| run | 0° | 90° | 180° | 270° | time |
|---|---|---|---|---|---|
| `--transforms` | .984 | .984 | .984 | .983 | 77 s |
| `--view`, source framing | .984 | .985 | .984 | .984 | 78 s |
| `--view`, shared framing | .981 | .983 | .979 | .983 | 76 s |
| single view (view 0, single-view weights) | .853 | .759 | .782 | .758 | 59 s |

Comparing the 90° silhouette with the 270° image and vice versa gives .77, so the azimuth sense is
right. The object is left-right symmetric, so this table cannot show a mirrored reconstruction; the
goldens from upstream's code and the orbit test rule that out. The
single-view row has a handicap: its framing and default 49° FOV do not match these cameras.

The default textured 1024 cascade (`--transforms`, 17270 tokens) scores .988 / .987 / .989 / .987 and
takes 675 s; the face, ears and nose ring line up with the photos in every view.

The single-view path is unchanged: same mesh, byte for byte (`.ply`), as the build before this work.

Not run: a numerical comparison of the whole pipeline with the PyTorch implementation.

// Posed views for Pixal3D's multi-view conditioning (docs/spec/35-pixal3d-multiview.md).
//
// Every view has a camera-to-world pose; the SAME 3-D grid is projected into each view and the
// sampled features are averaged, so the DiT sees one conditioning of the single-view shape. Poses
// are the Blender / NeRF convention of upstream's transforms.json: z-up world, camera looking
// along its own -Z with +Y up, front view at (0, -d, 0).
#pragma once
#include "multiview.h"
#include "pixal3d.h"

#include <array>
#include <string>
#include <vector>

namespace trellis {

using Mat4 = std::array<double, 16>;   // row-major

struct PosedView {
    std::string image;
    Mat4  c2w{};
    float camera_angle_x = 0;          // horizontal FOV, radians
};

struct PosedRig {
    std::vector<PosedView> views;      // view 0 is the main view
    float mesh_scale = 1.0f;
};

// The multi-view weights were trained on 20-degree renders whose framing leaves this margin around
// the unit cube (distance 3.1192 = 1.1 x the closed-form 2.8357). Our cutouts leave the same 10 %.
constexpr float kPixal3dMvFov    = 0.3490658503988659f;
constexpr float kPixal3dMvMargin = 1.1f;

// Camera at `distance` from the origin, looking at it; azimuth/elevation as in ViewSpec (90 = the
// camera on world +X). Well defined at elevation +-90, where the azimuth sets the image's roll.
Mat4 pixal3d_orbit_c2w(double az_deg, double el_deg, double distance);

// Rig for --view angles: every camera on one orbit, one FOV.
PosedRig pixal3d_orbit_rig(const std::vector<ViewSpec>& views, float camera_angle_x,
                           float mesh_scale, int extend_pixel);

// Upstream's transforms.json: "camera_angle_x" (top level, or per frame, which wins), optional
// "mesh_scale", and "frames" of {"file_path", "transform_matrix"}. Relative file paths are joined
// to `base_dir`. Returns false with `error` on anything malformed.
bool parse_transforms(const std::string& json, const std::string& base_dir, PosedRig& out, std::string& error);
// `path` is the file, or a directory holding a transforms.json.
bool load_transforms(const std::string& path, PosedRig& out, std::string& error);

// One projection camera per view: calc_i = F * inv(C_0) * C_i, where F is the canonical front
// view at view 0's distance. View 0 therefore always projects like the single-view camera.
// Throws std::invalid_argument on a degenerate pose.
std::vector<CameraParams> pixal3d_rig_cameras(const PosedRig& rig);

// Largest element-wise difference between view 0's pose and the canonical front view. Above
// ~1e-4 the model comes out posed in view 0's frame rather than the world's.
double pixal3d_main_view_deviation(const PosedRig& rig);

// Horizontal FOV of a W-wide frame once padded to `side` >= W pixels.
float pixal3d_padded_fov(float camera_angle_x, int W, int side);

} // namespace trellis

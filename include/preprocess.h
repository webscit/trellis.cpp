// Image preprocessing for TRELLIS.2: load -> white-bg removal -> square crop ->
// premultiply on black -> resize -> ImageNet normalize -> [3,S,S] torch CHW.
#pragma once
#include <vector>
#include <string>

namespace trellis {
struct Model;
// Returns [3*S*S] float in torch CHW order (== ggml [S,S,3,1]), or empty on failure.
std::vector<float> preprocess_image(const std::string& path, int S = 512);

// Non-neural background removal: existing alpha if present, else white-bg threshold;
// bbox-crop + premultiply on transparent black -> square RGBA uint8 cutout (size in `sz`).
std::vector<unsigned char> threshold_cutout(const std::string& path, int& sz);

// True when the image carries a real (not all-opaque) alpha channel, i.e. it is
// pre-matted and needs no background removal.
bool image_has_alpha(const std::string& path);

// BiRefNet background removal: run the matte, restore it to the source aspect ratio, then
// bbox-crop and premultiply -> square RGBA uint8 cutout
// (size returned in `sz`). bm = loaded birefnet model, gpu = device for the deform kernel.
std::vector<unsigned char> birefnet_cutout(const std::string& path, const Model& bm, int gpu, int& sz);
// The steps behind the two cutouts, for callers that frame several views together: the
// uncropped source with its matte, the foreground box, and the premultiplied square crop.
struct Matte {
    int W = 0, H = 0;
    std::vector<unsigned char> rgba;   // [W*H*4] source pixels
    std::vector<float> alpha;          // [W*H]
    bool empty() const { return rgba.empty(); }
};
struct MatteBox { int cx = 0, cy = 0, w = 0, h = 0, half = 0; };   // half: half the crop side, 10 % margin included
Matte threshold_matte(const std::string& path);
Matte birefnet_image_matte(const std::string& path, const Model& bm, int gpu);
MatteBox matte_box(const Matte& m);
// The side x side square whose top-left source pixel is (x0, y0); outside the source is transparent.
std::vector<unsigned char> crop_matte(const Matte& m, int x0, int y0, int side);

// Resize a square RGB/RGBA-uint8 cutout to SxS, ImageNet-normalize -> [3,S,S] torch CHW.
std::vector<float> normalize_cutout(const std::vector<unsigned char>& rgb, int sz, int S);

// Resize a square RGB-uint8 cutout to SxS and scale to [0,1] WITHOUT ImageNet normalization
// -> [3,S,S] torch CHW. The NAF guide branch (Pixal3D) consumes the raw [0,1] image, not the
// normalized one that feeds DINOv3.
std::vector<float> cutout_to_chw01(const std::vector<unsigned char>& rgb, int sz, int S);

// Direct3D-V3 image preprocessing: tight alpha>0 crop, composite over gray (127),
// BGR channel swap (matching direct3d/utils/image.py), pad square with white (255),
// resize to SxS, ImageNet-normalize -> [3,S,S] torch CHW.
// Input `rgba` is premultiplied RGBA uint8 of size `sz x sz` (as returned by birefnet_cutout / threshold_cutout).
std::vector<float> normalize_cutout_direct3d(const std::vector<unsigned char>& rgba, int sz, int S);
} // namespace trellis

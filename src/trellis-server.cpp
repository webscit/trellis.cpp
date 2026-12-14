// trellis-server — resident HTTP wrapper around the TRELLIS.2 image->3D pipeline.
//
//   GET  /health     -> "ok"
//   GET  /capabilities -> {"multiview":true,"models":{...},"retopo":bool}
//   POST /generate    multipart/form-data with an "image" file part; optional text
//                      fields "seed", "resolution" (512/1024/1536), "bg_removal"
//                      (threshold|birefnet), "uv" (xatlas = default, unique
//                      chart space; box = faster projection), "band" (narrow-band
//                      DC remesh band width, default 1 — see --band), "model"
//                      (trellis|pixal3d|direct3d — one directory holds them all), "faces"
//                      (QEM decimation face target, >= 1000 or "auto" — see
//                      --faces), "atlas" (UV atlas px, 256..8192 or "auto"),
//                      "webp" (on|off; off = PNG textures), and for
//                      pixal3d the camera: "fov" (degrees), "mesh_scale",
//                      "extend_pixel", "texture" (on|off; off = geometry
//                      only, like --no-texture), and "normal_map" (on|off;
//                      on = bake a tangent-space normal map, like --normal-map).
//                      3D printing (docs/spec/32-print-ready.md): "watertight" (on|off;
//                      on = the GLB is one closed manifold solid, like --watertight),
//                      "print_base" (0..0.5 or auto, flat base), "print_wall" (mm), "print_size"
//                      (mm), "print_interior" (auto|solid|hollow), and "3mf" (on|off; on also builds a textured 3MF, served by
//                      GET /jobs/{id}/3mf -- /jobs only). "print_colors" (0 or 2..32) makes that
//                      3MF carry N filament colours instead of the texture (needs 3mf=on); "print_speck" (mm2)
//                      and "print_color_lift" tune it; "print_color_res" (mm, 0 = whole
//                      triangles) paints large triangles in parts.
//                      "tex_res" (auto|512|1024); quad retopology: "retopo" (on|off),
//                      "retopo_grid", "retopo_first_faces", "retopo_final_faces",
//                      "retopo_atlas", "retopo_no_weld_fill", "retopo_dual_pbr". Direct3D-V3
//                      (one image): "d3d_steps", "d3d_cfg", "d3d_max_tokens" and the file
//                      parts "coarse_mesh" (implies model=direct3d) and "geom_image".
//                      Returns model/gltf-binary.
//
//                    Multi-view (docs/spec/30-multiview.md): send several "image" parts
//                    of the same object plus "azimuths" (comma list, one per image in
//                    the same order; degrees, front|back|left|right|top|bottom, or auto)
//                    and optionally "elevations" (default 0). "azimuths" is required with
//                    more than one image. Also "blend_temp" (one value or ss,shape,tex),
//                    "front_axis" (-y|+y|+x|-x|ref-z|ref-x), "yaw_offset" (degrees or
//                    auto), "mv_ss" (blend|union|fill), "mv_visibility"
//                    and "check_views" (on|off). One image and
//                    no angle fields is exactly the single-image request.
//                    With model=pixal3d (docs/spec/35-pixal3d-multiview.md) the same form is
//                    accepted without auto azimuths and the blend fields, plus "mv_framing"
//                    (shared|source); or send "transforms" (the text of a transforms.json, one
//                    frame per image, same order) instead of any angle or camera field.
//   POST /refine      multipart/form-data with a "mesh" file part (GLB, OBJ, PLY or STL, detected by
//                    magic) and one or more "image" parts plus every /generate field
//                    (angles, blend, seed, resolution, texture, faces, atlas, ...), and
//                    "refine_coords" (auto|encoder|voxel) and "restore_transform" (on|off).
//                    Re-generates the mesh from the view(s) on the mesh's own voxels
//                    (docs/spec/31-mesh-refine.md). model=pixal3d|direct3d -> 400.
//   POST /texture     the /refine form ("mesh" + "image" parts, the same view fields), but paints
//                    the mesh and keeps its triangles (docs/spec/33-texture-only.md). "3mf"=on
//                    writes those triangles (no watertight rebuild) at the file's size unless
//                    "print_size"; "watertight", "faces", "print_base", "normal_map" -> 400.
//                    "mesh_up" (auto|x|-x|y|-y|z|-z) and "mesh_yaw" (0|90|180|270) for /refine
//                    and /texture.
//   POST /jobs        asynchronous form of the three above (same fields; "task"=refine|texture
//                    selects /refine or /texture) -> 202 {"id","status","position"}. Use it for long runs: the
//                    synchronous endpoints hold one request open for the whole run, which a
//                    browser or proxy may time out (Firefox gives up after 300 s).
//   GET  /jobs/{id}         -> {"status": queued|running|done|error, "position", "elapsed",
//                              "error"}
//   GET  /jobs/{id}/result  -> model/gltf-binary (409 while queued/running)
//   GET  /jobs/{id}/3mf     -> model/3mf, when the job was submitted with "3mf"=on (else 404)
//   GET  /jobs/{id}/report  -> the printability report as JSON, for a watertight job (else 404)
//   DELETE /jobs/{id}       cancels a queued job or frees a finished one (409 while running).
//                    Finished jobs are kept for 60 minutes.
//
// Launch-time defaults come from CLI flags (see trellis::parse_args);
// each request copies those defaults and applies its own overrides. The model
// directory is resolved once; each request runs the full pipeline via trellis_run()
// (per-stage load/free, like trellis-cli) on a single worker thread, in arrival order.
// Keeping the process resident avoids re-initializing the GPU backend on every request.
#include "mesh_io.h"
#include "pixal3d_views.h"
#include "trellis_args.h"
#include "trellis_run.h"
#include "retopo_process.h"
#include "httplib.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <random>
#include <thread>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <utility>
#include <string>
#include <stdexcept>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <vector>
#ifdef __linux__
#include <unistd.h>
#endif

namespace {

std::string read_file_bytes(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

bool write_file_bytes(const std::string& path, const std::string& data) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f.write(data.data(), (std::streamsize) data.size());
    return f.good();
}

// std::tmpnam on MSVC yields drive-root paths ("\sXXX.N") that a non-elevated
// process cannot write; stage scratch files in the real temp directory instead.
std::string temp_stem(const std::string& workdir = {}) {
    static std::atomic<unsigned> counter{0};
    std::error_code ec;
    std::filesystem::path dir = workdir.empty() ? std::filesystem::temp_directory_path(ec)
                                                : std::filesystem::absolute(workdir);
    if (ec) dir = ".";
    std::filesystem::create_directories(dir,ec);
    if (ec) throw std::runtime_error("cannot create request workdir: " + ec.message());
    auto n = counter.fetch_add(1);
    return (dir / ("trellis-req-" + std::to_string(n))).string();
}

void bad_request(httplib::Response& res, const std::string& msg) {
    res.status = 400;
    res.set_content(msg + "\n", "text/plain");
}

bool parse_bool_str(const std::string& s, bool& out) {
    if (s == "on" || s == "1" || s == "true") { out = true; return true; }
    if (s == "off" || s == "0" || s == "false") { out = false; return true; }
    return false;
}

bool parse_int_str(const std::string& s, int& out) {
    if (s.empty()) return false;
    char* end = nullptr;
    const long v = std::strtol(s.c_str(), &end, 10);
    if (end == s.c_str() || *end) return false;
    out = (int)v;
    return true;
}

bool parse_float_str(const std::string& s, float& out) {
    if (s.empty()) return false;
    char* end = nullptr;
    const float v = std::strtof(s.c_str(), &end);
    if (end == s.c_str() || *end || !std::isfinite(v)) return false;
    out = v;
    return true;
}

// The staged extension of an uploaded mesh. Content decides where it can: binary glTF, PLY, binary
// STL (84 + 50 * facet count bytes) or ASCII STL ("solid"); else the file name; else OBJ text.
// load_mesh re-checks.
std::string mesh_ext_for_upload(const std::string& filename, const std::string& bytes) {
    if (bytes.size() >= 4 && bytes.compare(0, 4, "glTF") == 0) return ".glb";
    if (bytes.size() >= 4 && (bytes.compare(0, 4, "ply\n") == 0 || bytes.compare(0, 4, "ply\r") == 0)) return ".ply";
    uint32_t nf = 0;
    if (bytes.size() >= 84) std::memcpy(&nf, bytes.data() + 80, 4);
    if ((bytes.size() >= 84 && bytes.size() == 84 + 50ull * nf) || bytes.compare(0, 5, "solid") == 0) return ".stl";
    const size_t dot = filename.find_last_of('.');
    if (dot != std::string::npos) {
        std::string ext = filename.substr(dot);
        for (char& c : ext) c = (char)std::tolower((unsigned char)c);
        if (ext == ".glb" || ext == ".gltf" || ext == ".obj" || ext == ".ply" || ext == ".stl") return ext;
    }
    return ".obj";
}

bool model_file_exists(const std::string& dir, const char* name) {
    std::error_code ec;
    return std::filesystem::is_regular_file(std::filesystem::path(dir) / name, ec);
}

bool retopo_driver_available() {
    namespace fs = std::filesystem;
    std::error_code ec;
#ifdef _WIN32
    return fs::is_regular_file(trellis::retopo_process::executable_directory() / "trellis-retopo-atlas.exe", ec);
#elif defined(__linux__)
    const fs::path driver = fs::canonical("/proc/self/exe", ec).parent_path() / "trellis-retopo-atlas";
    return !ec && access(driver.c_str(), X_OK) == 0;
#else
    return false;
#endif
}

// Field overrides shared by every endpoint that runs the pipeline. Returns false (with a 400
// already set on `res`) on an invalid value.
bool apply_common_fields(const httplib::Request& req, trellis::TrellisParams& p, httplib::Response& res) {
    if (req.has_file("seed")) p.seed = (uint32_t) atoi(req.get_file_value("seed").content.c_str());
    if (req.has_file("resolution")) p.set_res(atoi(req.get_file_value("resolution").content.c_str()));
    if (req.has_file("bg_removal")) {
        const std::string& bg = req.get_file_value("bg_removal").content;
        if (bg == "auto") p.birefnet = -1;
        else if (bg == "birefnet") p.birefnet = 1;
        else p.birefnet = 0;
    }
    if (req.has_file("uv")) p.xatlas = (req.get_file_value("uv").content == "xatlas");
    if (req.has_file("band")) p.band = atoi(req.get_file_value("band").content.c_str());
    if (req.has_file("atlas")) {
        std::string error;
        if (!trellis::parse_atlas_arg(req.get_file_value("atlas").content.c_str(), p, error)) {
            bad_request(res, error);
            return false;
        }
    }
    if (req.has_file("faces")) {
        std::string error;
        if (!trellis::parse_faces_arg(req.get_file_value("faces").content.c_str(), p, error) ||
            !trellis::check_faces_compat(p, error)) {   // launch-time --decim + per-request faces
            bad_request(res, error);
            return false;
        }
    }
    // Model families share one model directory, so a single resident server can serve
    // TRELLIS.2, Pixal3D, or Direct3D-V3 per request.
    if (req.has_file("model")) {
        const std::string& m = req.get_file_value("model").content;
        if      (m == "pixal3d")  { p.family = trellis::ModelFamily::Pixal3D;  p.direct3d = false; }
        else if (m == "trellis")  { p.family = trellis::ModelFamily::Trellis;  p.direct3d = false; }
        else if (m == "direct3d") { p.family = trellis::ModelFamily::Direct3D; p.direct3d = true;  }
        else { bad_request(res, "model must be trellis, pixal3d, or direct3d"); return false; }
    }
    // Camera, for pixal3d. Unlike every other knob these describe the IMAGE rather than the
    // run, so a launch-time default is close to useless on a server taking arbitrary uploads.
    for (const auto& field : {std::pair<const char*, const char*>{"fov", "fov"},
                              {"mesh_scale", "mesh-scale"}, {"extend_pixel", "extend-pixel"}}) {
        if (!req.has_file(field.first)) continue;
        std::string error;
        if (!trellis::parse_camera_arg(field.second, req.get_file_value(field.first).content.c_str(), p, error)) {
            bad_request(res, error);
            return false;
        }
    }
    if (req.has_file("texture")) {
        bool v = true;
        if (!parse_bool_str(req.get_file_value("texture").content, v)) {
            bad_request(res, "texture must be on or off");
            return false;
        }
        p.texture = v;
    }
    if (req.has_file("tex_res")) {
        const std::string& tr = req.get_file_value("tex_res").content;
        if (tr == "auto") {
            p.tex_res = -1;
        } else {
            int v = 0;
            if (!parse_int_str(tr, v) || (v != 512 && v != 1024)) {
                bad_request(res, "tex_res must be auto, 512, or 1024");
                return false;
            }
            p.tex_res = v;
        }
    }
    if (req.has_file("d3d_steps")) {
        int v = 0;
        if (!parse_int_str(req.get_file_value("d3d_steps").content, v) || v <= 0) {
            bad_request(res, "d3d_steps must be a positive integer");
            return false;
        }
        p.d3d_steps = v;
    }
    if (req.has_file("d3d_cfg")) {
        float v = 0.0f;
        if (!parse_float_str(req.get_file_value("d3d_cfg").content, v) || v < 0.0f) {
            bad_request(res, "d3d_cfg must be a non-negative number");
            return false;
        }
        p.d3d_cfg = v;
    }
    if (req.has_file("d3d_max_tokens")) {
        int v = 0;
        if (!parse_int_str(req.get_file_value("d3d_max_tokens").content, v) || v <= 0) {
            bad_request(res, "d3d_max_tokens must be a positive integer");
            return false;
        }
        p.d3d_max_tokens = v;
    }
    if (req.has_file("retopo")) {
        bool v = false;
        if (!parse_bool_str(req.get_file_value("retopo").content, v)) {
            bad_request(res, "retopo must be on or off");
            return false;
        }
        p.retopo = v;
    }
    if (req.has_file("retopo_grid")) {
        int v = 0;
        if (!parse_int_str(req.get_file_value("retopo_grid").content, v) || (v != 512 && v != 1024 && v != 1536)) {
            bad_request(res, "retopo_grid must be 512, 1024, or 1536");
            return false;
        }
        p.retopo_grid = v;
    }
    if (req.has_file("retopo_first_faces")) {
        int v = 0;
        if (!parse_int_str(req.get_file_value("retopo_first_faces").content, v) || v < 0) {
            bad_request(res, "retopo_first_faces must be >= 0");
            return false;
        }
        p.retopo_first_faces = v;
    }
    if (req.has_file("retopo_final_faces")) {
        int v = 0;
        if (!parse_int_str(req.get_file_value("retopo_final_faces").content, v) || v <= 0) {
            bad_request(res, "retopo_final_faces must be > 0");
            return false;
        }
        p.retopo_final_faces = v;
    }
    if (req.has_file("retopo_atlas")) {
        int v = 0;
        if (!parse_int_str(req.get_file_value("retopo_atlas").content, v) || (v != 1024 && v != 2048 && v != 4096)) {
            bad_request(res, "retopo_atlas must be 1024, 2048, or 4096");
            return false;
        }
        p.retopo_atlas = v;
    }
    if (req.has_file("retopo_no_weld_fill")) {
        bool v = false;
        if (!parse_bool_str(req.get_file_value("retopo_no_weld_fill").content, v)) {
            bad_request(res, "retopo_no_weld_fill must be on or off");
            return false;
        }
        p.retopo_no_weld_fill = v;
    }
    if (req.has_file("retopo_dual_pbr")) {
        bool v = false;
        if (!parse_bool_str(req.get_file_value("retopo_dual_pbr").content, v)) {
            bad_request(res, "retopo_dual_pbr must be on or off");
            return false;
        }
        p.retopo_dual_pbr = v;
    }
    if (p.retopo) {
        if (p.retopo_grid == 0) p.retopo_grid = p.cascade ? p.hr_res : 512;
        if (p.retopo_final_faces <= 0) p.retopo_final_faces = 50000;
        if ((p.retopo_grid != 512 && p.retopo_grid != 1024 && p.retopo_grid != 1536) ||
            p.retopo_first_faces < 0 || p.retopo_final_faces <= 0 ||
            (p.retopo_atlas != 1024 && p.retopo_atlas != 2048 && p.retopo_atlas != 4096)) {
            bad_request(res, "invalid retopo settings");
            return false;
        }
        if (!p.texture) {
            bad_request(res, "retopo requires texture=on");
            return false;
        }
    }
    if (req.has_file("normal_map")) {
        const std::string& n = req.get_file_value("normal_map").content;
        if      (n == "off" || n == "0" || n == "false") p.normal_map = 0;
        else if (n == "on"  || n == "1" || n == "true")  p.normal_map = 1;
        else { bad_request(res, "normal_map must be on or off"); return false; }
    }
    if (req.has_file("watertight")) {
        const std::string& w = req.get_file_value("watertight").content;
        if      (w == "off" || w == "0" || w == "false") p.watertight = false;
        else if (w == "on"  || w == "1" || w == "true")  { p.watertight = true; p.watertight_explicit = true; }
        else { bad_request(res, "watertight must be on or off"); return false; }
    }
    for (const auto& field : {std::pair<const char*, const char*>{"print_size", "print-size"},
                              {"print_base", "print-base"}, {"print_wall", "print-wall"},
                              {"print_interior", "print-interior"}, {"print_colors", "print-colors"},
                              {"print_speck", "print-speck"}, {"print_color_lift", "print-color-lift"},
                              {"print_color_res", "print-color-res"}}) {
        if (!req.has_file(field.first)) continue;
        std::string error;
        if (!trellis::parse_print_arg(field.second, req.get_file_value(field.first).content.c_str(), p, error)) {
            bad_request(res, error);
            return false;
        }
    }
    if (req.has_file("3mf")) {
        const std::string& m = req.get_file_value("3mf").content;
        if      (m == "off" || m == "0" || m == "false") p.out_3mf.clear();
        else if (m == "on"  || m == "1" || m == "true")  { p.out_3mf = "pending"; p.watertight = true; }   // path set in make_job
        else { bad_request(res, "3mf must be on or off"); return false; }
    } else p.out_3mf.clear();   // a launch-time --3mf path is not per-request state
    p.print_report.clear();     // likewise; make_job points it at the job's own file
    if (p.print_colors > 0 && p.out_3mf.empty()) { bad_request(res, "print_colors needs 3mf=on"); return false; }
    {
        std::string error;
        if (!trellis::check_print_compat(p, error)) { bad_request(res, error); return false; }
    }
    if (req.has_file("webp")) {
        const std::string& w = req.get_file_value("webp").content;
        p.webp = (w == "off" || w == "0" || w == "false") ? 0
               : (w == "on"  || w == "1" || w == "true")  ? 1 : -1;
    }
    // Multi-view blend knobs (meaningful with several images). A launch-time default is not this
    // request's choice, so only the request's own fields count against Pixal3D.
    p.mv_blend_opt.clear();
    for (const char* f : { "blend_temp", "mv_ss", "mv_visibility", "check_views", "front_axis", "yaw_offset" })
        if (req.has_file(f)) { p.mv_blend_opt = f; break; }
    if (req.has_file("mv_framing") &&
        !trellis::parse_mv_framing(req.get_file_value("mv_framing").content, p.mv_source_framing)) {
        bad_request(res, "mv_framing must be shared or source"); return false;
    }
    if (req.has_file("blend_temp")) {
        std::string error;
        if (!trellis::parse_blend_temps(req.get_file_value("blend_temp").content, p, error)) {
            bad_request(res, error.replace(0, 10, "blend_temp")); return false;
        }
    }
    if (req.has_file("mv_ss")) {
        if (!trellis::parse_mv_ss(req.get_file_value("mv_ss").content, p.mv_ss)) {
            bad_request(res, "mv_ss must be blend, union or fill"); return false;
        }
    }
    if (req.has_file("mv_visibility")) {
        const std::string& v = req.get_file_value("mv_visibility").content;
        p.mv_visibility = v == "on" || v == "1" || v == "true";
    }
    if (req.has_file("check_views")) {
        const std::string& v = req.get_file_value("check_views").content;
        p.check_views = v == "on" || v == "1" || v == "true";
    }
    if (req.has_file("front_axis")) {
        const std::string& v = req.get_file_value("front_axis").content;
        trellis::FrontAxis fa;
        if (!trellis::parse_front_axis(v, fa)) { bad_request(res, "front_axis must be one of -y, +y, +x, -x, ref-z, ref-x"); return false; }
        p.front_axis = v;
    }
    if (req.has_file("yaw_offset")) {
        const std::string& v = req.get_file_value("yaw_offset").content;
        p.yaw_auto = v == "auto";
        if (p.yaw_auto) {
            p.yaw_offset = 0;
        } else {
            char* end = nullptr;
            const float f = std::strtof(v.c_str(), &end);
            if (end == v.c_str() || *end || !std::isfinite(f)) { bad_request(res, "yaw_offset must be a number of degrees"); return false; }
            p.yaw_offset = f;
        }
    }
    return true;
}

std::vector<std::string> split_commas(const std::string& s) {
    std::vector<std::string> out;
    size_t b = 0;
    for (;;) {
        const size_t e = s.find(',', b);
        std::string t = s.substr(b, e == std::string::npos ? std::string::npos : e - b);
        while (!t.empty() && std::isspace((unsigned char)t.front())) t.erase(t.begin());
        while (!t.empty() && std::isspace((unsigned char)t.back())) t.pop_back();
        out.push_back(t);
        if (e == std::string::npos) break;
        b = e + 1;
    }
    return out;
}

// The angles of `n` uploaded images from the "azimuths" / "elevations" fields. Each azimuth goes
// through parse_view_spec (so names work and the CLI's rules apply). Returns false with `error`.
bool parse_view_angles(const httplib::Request& req, size_t n, std::vector<trellis::ViewSpec>& out,
                       std::string& error) {
    out.assign(n, trellis::ViewSpec{});
    const bool has_az = req.has_file("azimuths"), has_el = req.has_file("elevations");
    if (n > 1 && !has_az) { error = "azimuths is required when more than one image is sent"; return false; }
    if (has_az) {
        const auto az = split_commas(req.get_file_value("azimuths").content);
        if (az.size() != n) {
            error = "azimuths has " + std::to_string(az.size()) + " entries for " + std::to_string(n) + " image(s)";
            return false;
        }
        for (size_t i = 0; i < n; ++i) {
            trellis::ViewSpec v;
            if (!trellis::parse_view_spec("x:" + az[i], v, error) || v.image != "x") {
                error = "bad azimuth '" + az[i] + "'";
                return false;
            }
            out[i].az_deg = v.az_deg;
            out[i].el_deg = v.el_deg;   // a name like "top" carries its elevation
            out[i].auto_az = v.auto_az; // "auto": estimated from the silhouettes
            if (i == 0 && v.auto_az) { error = "the first image is the reference view; its azimuth cannot be auto"; return false; }
        }
    }
    if (has_el) {
        const auto el = split_commas(req.get_file_value("elevations").content);
        if (el.size() != n) {
            error = "elevations has " + std::to_string(el.size()) + " entries for " + std::to_string(n) + " image(s)";
            return false;
        }
        for (size_t i = 0; i < n; ++i) {
            char* end = nullptr;
            const float f = std::strtof(el[i].c_str(), &end);
            if (el[i].empty() || *end || !std::isfinite(f) || f < -90 || f > 90) {
                error = "bad elevation '" + el[i] + "' (degrees within [-90, 90])";
                return false;
            }
            out[i].el_deg = f;
        }
    }
    return true;
}

std::string json_escape(const std::string& s) {
    std::string out;
    for (char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if ((unsigned char)c < 0x20) break;
                out += c;
        }
    }
    return out;
}

void json_error(httplib::Response& res, int status, const std::string& msg) {
    res.status = status;
    res.set_content("{\"error\":\"" + json_escape(msg) + "\"}", "application/json");
}

// One pipeline run: validated params plus the uploaded bytes, staged to disk only when the
// worker picks it up.
struct Job {
    enum class State { Queued, Running, Done, Error, Cancelled };
    std::string id;
    bool refine = false;
    bool texture = false;            // /texture: paint the uploaded mesh (refine is false)
    bool sync = false;               // /generate, /refine: the handler waits and then drops it
    trellis::TrellisParams p;
    std::string stem;
    std::vector<std::string> staged; // file paths, parallel to `bytes`
    std::vector<std::string> bytes;
    size_t n_images = 0;
    State state = State::Queued;
    std::string glb;
    std::string model_3mf;   // the 3MF bytes, when the request asked for one
    std::string report;      // printability report (JSON), for a watertight job
    std::string error;
    std::chrono::steady_clock::time_point created = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point started, finished;
};

const char* state_name(Job::State s) {
    switch (s) {
        case Job::State::Queued:    return "queued";
        case Job::State::Running:   return "running";
        case Job::State::Done:      return "done";
        case Job::State::Error:     return "error";
        case Job::State::Cancelled: return "cancelled";
    }
    return "?";
}

// Validates a /generate, /refine or /jobs request into a Job. Returns nullptr with a 400 (or
// 500) already set on `res`.
std::shared_ptr<Job> make_job(const httplib::Request& req, httplib::Response& res,
                              const trellis::TrellisParams& base, bool refine, bool texture = false) {
    const bool with_mesh = refine || texture;
    if (with_mesh && !req.has_file("mesh")) {
        json_error(res, 400, "missing 'mesh' file part (GLB, OBJ, PLY or STL)");
        return nullptr;
    }
    if (!req.has_file("image")) {
        json_error(res, 400, "missing 'image' file part");
        return nullptr;
    }
    const auto images = req.get_file_values("image");

    auto job = std::make_shared<Job>();
    job->refine = refine;
    job->texture = texture;
    job->n_images = images.size();
    // Per-request params start from the launch defaults, then apply overrides.
    trellis::TrellisParams& p = job->p;
    p = base;
    if (!apply_common_fields(req, p, res)) return nullptr;
    if (req.has_file("texture_mesh")) {
        bad_request(res, "send the mesh to paint as the 'mesh' part of POST /texture (or /jobs with task=texture)");
        return nullptr;
    }
    p.coarse_mesh.clear();   // per-request inputs, never launch-time defaults
    p.geom_image.clear();
    if (req.has_file("coarse_mesh")) {   // implies Direct3D-V3
        p.family = trellis::ModelFamily::Direct3D;
        p.direct3d = true;
    }
    std::vector<trellis::ViewSpec> angles;
    p.transforms.clear();   // like the images, never a launch-time default
    trellis::PosedRig rig;
    const bool posed = req.has_file("transforms");
    if (posed) {
        std::string error;
        const char* bad = nullptr;
        if      (p.family != trellis::ModelFamily::Pixal3D) bad = "transforms needs model=pixal3d";
        else if (req.has_file("azimuths") || req.has_file("elevations") || req.has_file("fov") ||
                 req.has_file("mesh_scale") || req.has_file("extend_pixel") || req.has_file("mv_framing"))
            bad = "transforms carries the cameras; drop azimuths, elevations, fov, mesh_scale, extend_pixel and mv_framing";
        if (bad) { bad_request(res, bad); return nullptr; }
        if (!trellis::parse_transforms(req.get_file_value("transforms").content, "", rig, error)) {
            bad_request(res, error); return nullptr;
        }
        if (rig.views.size() != images.size()) {
            bad_request(res, "transforms has " + std::to_string(rig.views.size()) + " frames for " +
                             std::to_string(images.size()) + " image(s)");
            return nullptr;
        }
        // Images pair with frames by order. Uploads that carry another frame's name are out of order.
        auto base = [](const std::string& f) { return f.substr(f.find_last_of("/\\") + 1); };
        for (size_t i = 0; i < images.size(); ++i)
            for (size_t k = 0; k < images.size(); ++k)
                if (k != i && !images[i].filename.empty() && base(images[i].filename) == base(rig.views[k].image) &&
                    base(images[i].filename) != base(rig.views[i].image)) {
                    bad_request(res, "image parts must be in the order of the transforms frames (" +
                                     base(images[i].filename) + " is frame " + std::to_string(k) + ")");
                    return nullptr;
                }
        p.fov_deg = 0; p.mesh_scale = 1.0f; p.extend_pixel = 0; p.mv_source_framing = false;
    }
    if (!posed) {
        std::string error;
        if (!parse_view_angles(req, images.size(), angles, error)) { bad_request(res, error); return nullptr; }
    }
    if ((int)images.size() > trellis::kMaxViews) {
        bad_request(res, "at most " + std::to_string(trellis::kMaxViews) + " images are supported");
        return nullptr;
    }
    if (p.family == trellis::ModelFamily::Pixal3D) {
        if (with_mesh) {
            bad_request(res, "model=pixal3d does not support /refine or /texture; use model=trellis");
            return nullptr;
        }
        if (posed || images.size() > 1) {
            if (!p.mv_blend_opt.empty()) {
                bad_request(res, p.mv_blend_opt + " steers the TRELLIS.2 view blend and has no effect on model=pixal3d; drop it");
                return nullptr;
            }
            for (const auto& a : angles)
                if (a.auto_az) { bad_request(res, "model=pixal3d needs every azimuth; it cannot be auto"); return nullptr; }
        }
    }
    if (p.direct3d) {
        if (with_mesh) {
            bad_request(res, "model=direct3d does not support /refine or /texture; use model=trellis");
            return nullptr;
        }
        if (images.size() > 1) { bad_request(res, "model=direct3d takes a single image"); return nullptr; }
    }
    if (p.retopo_dual_pbr) {
        const bool dual_ok = p.retopo && p.tex_res == 512 &&
            (p.direct3d || (p.family == trellis::ModelFamily::Trellis && p.cascade && p.hr_res == 1024));
        if (!dual_ok) {
            bad_request(res, "retopo_dual_pbr requires retopo=on and tex_res=512 (with trellis@1024 or direct3d)");
            return nullptr;
        }
    }
    if (images.size() < 2 || p.family != trellis::ModelFamily::Pixal3D) {
        if (req.has_file("mv_framing") && p.mv_source_framing) {
            bad_request(res, "mv_framing=source needs model=pixal3d with several images"); return nullptr;
        }
        p.mv_source_framing = false;   // a launch-time default that does not apply here
    }

    std::string mesh_bytes;
    if (with_mesh) {
        mesh_bytes = req.get_file_value("mesh").content;
        if (mesh_bytes.size() < 4) { bad_request(res, "mesh part is empty"); return nullptr; }
        if (req.has_file("mesh_up")) {
            const std::string& v = req.get_file_value("mesh_up").content;
            trellis::MeshUp up;
            if (!trellis::parse_mesh_up(v, up)) { bad_request(res, "mesh_up must be auto, x, -x, y, -y, z or -z"); return nullptr; }
            p.mesh_up = v;
        }
        if (req.has_file("mesh_yaw") &&
            !trellis::parse_mesh_yaw(req.get_file_value("mesh_yaw").content, p.mesh_yaw)) {
            bad_request(res, "mesh_yaw must be 0, 90, 180 or 270");
            return nullptr;
        }
    }
    if (texture) {
        p.texture_mesh = "pending";   // the staged path is set below
        std::string error;
        if (!trellis::apply_texture_mesh_rules(p, error)) { bad_request(res, error); return nullptr; }
    }
    if (refine) {
        if (req.has_file("refine_coords")) {
            const std::string& v = req.get_file_value("refine_coords").content;
            if      (v == "auto")    p.refine_coords = -1;
            else if (v == "voxel")   p.refine_coords = 0;
            else if (v == "encoder") p.refine_coords = 1;
            else { bad_request(res, "refine_coords must be auto, encoder or voxel"); return nullptr; }
        }
        if (req.has_file("restore_transform")) {
            const std::string& v = req.get_file_value("restore_transform").content;
            if      (v == "on" || v == "1" || v == "true")   p.refine_restore = true;
            else if (v == "off" || v == "0" || v == "false") p.refine_restore = false;
            else { bad_request(res, "restore_transform must be on or off"); return nullptr; }
        }
    }

    try {
        job->stem = temp_stem(p.retopo ? p.retopo_workdir : std::string{});
    } catch (const std::exception&) {
        json_error(res, 500, "failed to stage request files");
        return nullptr;
    }
    const std::string& stem = job->stem;
    // One image and no angle fields: exactly the historical request (p.image, no views).
    // Otherwise every image is a view: <stem>_v<i>.png at its azimuth/elevation.
    const bool multi = images.size() > 1 || req.has_file("azimuths") || req.has_file("elevations");
    if (posed) {
        // The staged copy points at the staged images; everything else is as validated above.
        p.image.clear();
        p.views.clear();
        std::string js = "{\"mesh_scale\":";
        char num[40];
        auto put = [&](double x) { snprintf(num, sizeof num, "%.17g", x); js += num; };
        put(rig.mesh_scale);
        js += ",\"frames\":[";
        for (size_t i = 0; i < images.size(); ++i) {
            job->staged.push_back(stem + "_v" + std::to_string(i) + ".png");
            job->bytes.push_back(images[i].content);
            js += std::string(i ? "," : "") + "{\"file_path\":\"" +
                  json_escape(std::filesystem::path(job->staged.back()).filename().string()) + "\",\"camera_angle_x\":";
            put(rig.views[i].camera_angle_x);
            js += ",\"transform_matrix\":[";
            for (int k = 0; k < 16; ++k) {
                js += k % 4 ? "," : k ? "],[" : "[";
                put(rig.views[i].c2w[k]);
            }
            js += "]]}";
        }
        js += "]}";
        p.transforms = stem + "_transforms.json";
        job->staged.push_back(p.transforms);
        job->bytes.push_back(std::move(js));
    } else if (multi) {
        p.image.clear();
        p.views.clear();
        for (size_t i = 0; i < images.size(); ++i) {
            job->staged.push_back(stem + "_v" + std::to_string(i) + ".png");
            job->bytes.push_back(images[i].content);
            p.views.push_back(trellis::ViewSpec{ job->staged.back(), angles[i].az_deg, angles[i].el_deg, angles[i].auto_az });
        }
    } else {
        p.image = stem + ".png";
        job->staged.push_back(p.image);
        job->bytes.push_back(images[0].content);
    }
    p.output = stem + ".glb";
    if (!p.out_3mf.empty()) p.out_3mf = stem + ".3mf";
    if (p.watertight || (texture && !p.out_3mf.empty())) p.print_report = stem + ".print.json";
    if (with_mesh) {
        const std::string path = stem + "_mesh" + mesh_ext_for_upload(req.get_file_value("mesh").filename, mesh_bytes);
        (texture ? p.texture_mesh : p.refine_mesh) = path;
        job->staged.push_back(path);
        job->bytes.push_back(std::move(mesh_bytes));
    }
    if (req.has_file("coarse_mesh")) {
        const auto& cf = req.get_file_value("coarse_mesh");
        if (cf.content.size() < 4) { bad_request(res, "coarse_mesh part is empty"); return nullptr; }
        p.coarse_mesh = stem + "_coarse" + mesh_ext_for_upload(cf.filename, cf.content);
        job->staged.push_back(p.coarse_mesh);
        job->bytes.push_back(cf.content);
    }
    if (req.has_file("geom_image")) {
        const auto& gf = req.get_file_value("geom_image");
        if (gf.content.size() < 4) { bad_request(res, "geom_image part is empty"); return nullptr; }
        p.geom_image = stem + "_geom.png";
        job->staged.push_back(p.geom_image);
        job->bytes.push_back(gf.content);
    }
    return job;
}

// Runs one job (worker thread only): stage inputs, trellis_run, read the GLB, clean up.
void execute(Job& job) {
    trellis::TrellisParams& p = job.p;
    for (size_t i = 0; i < job.staged.size(); ++i) {
        if (!write_file_bytes(job.staged[i], job.bytes[i])) {
            for (const auto& f : job.staged) std::remove(f.c_str());
            job.error = "failed to stage input image";
            return;
        }
    }
    fprintf(stderr, "[trellis-server] %s %s: %zu image(s), %zu-byte first image, seed %u, res %s, bg %s, uv %s, faces %d, atlas %s, webp %s, texture %s\n",
            job.texture ? "texture" : job.refine ? "refine" : "generate", job.id.c_str(), job.n_images, job.bytes[0].size(), p.seed,
            p.cascade ? std::to_string(p.hr_res).c_str() : "512",
            p.birefnet < 0 ? "auto" : (p.birefnet ? "birefnet" : "threshold"), p.xatlas ? "xatlas" : "box",
            trellis::qem_face_target(p), p.tex > 0 ? std::to_string(p.tex).c_str() : "auto",
            p.webp < 0 ? "auto" : (p.webp ? "on" : "off"), p.texture ? "on" : "off");
    job.bytes.clear();
    job.bytes.shrink_to_fit();
    std::string error_message = "3D reconstruction failed";
    try {
        int rc = trellis_run(p);
        if (rc == 0) job.glb = read_file_bytes(p.output);
        if (rc == 0 && !p.out_3mf.empty()) job.model_3mf = read_file_bytes(p.out_3mf);
        if (rc == 0 && !p.print_report.empty()) job.report = read_file_bytes(p.print_report);
    } catch (const std::exception& e) {
        fprintf(stderr, "[trellis-server] generate failed: %s\n", e.what());
        error_message = e.what();
    }
    for (const auto& f : job.staged) std::remove(f.c_str());
    std::remove(p.output.c_str());
    // trellis_run also writes sibling debug artifacts; clean them up too.
    std::remove((job.stem + ".ply").c_str());
    std::remove((job.stem + "_base.png").c_str());
    if (!p.out_3mf.empty()) std::remove(p.out_3mf.c_str());
    if (!p.print_report.empty()) std::remove(p.print_report.c_str());
    std::remove((job.stem + "_normal.png").c_str());
    if (job.glb.empty()) job.error = error_message;
}

// FIFO queue with a single worker: one pipeline run at a time, in arrival order. Finished
// /jobs entries are kept for kRetention so a client can fetch the result after a reload or a
// dropped connection; DELETE frees one early.
class JobQueue {
public:
    static constexpr std::chrono::minutes kRetention{60};

    JobQueue() : worker_([this] { run(); }) {}
    ~JobQueue() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        worker_.join();
    }

    void submit(const std::shared_ptr<Job>& job) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            prune_locked();
            job->id = new_id_locked();
            jobs_[job->id] = job;
            pending_.push_back(job);
        }
        cv_.notify_all();
    }

    // Blocks until the job leaves the queue/running states (the synchronous endpoints).
    void wait(const std::shared_ptr<Job>& job) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return job->state != Job::State::Queued && job->state != Job::State::Running; });
        jobs_.erase(job->id);
    }

    std::shared_ptr<Job> find(const std::string& id) {
        std::lock_guard<std::mutex> lk(mu_);
        prune_locked();
        auto it = jobs_.find(id);
        return it == jobs_.end() ? nullptr : it->second;
    }

    // Status JSON for GET /jobs/{id}.
    std::string status_json(const Job& job) {
        std::lock_guard<std::mutex> lk(mu_);
        size_t position = 0;
        for (size_t i = 0; i < pending_.size(); ++i)
            if (pending_[i].get() == &job) position = i + 1;
        const auto now = std::chrono::steady_clock::now();
        auto secs = [](auto d) { return std::chrono::duration<double>(d).count(); };
        std::string s = "{\"id\":\"" + job.id + "\",\"status\":\"" + state_name(job.state) + "\"";
        if (job.state == Job::State::Queued) s += ",\"position\":" + std::to_string(position);
        char buf[64];
        if (job.state == Job::State::Running) {
            snprintf(buf, sizeof buf, ",\"elapsed\":%.1f", secs(now - job.started));
            s += buf;
        }
        if (job.state == Job::State::Done || job.state == Job::State::Error) {
            snprintf(buf, sizeof buf, ",\"elapsed\":%.1f", secs(job.finished - job.started));
            s += buf;
        }
        if (job.state == Job::State::Done) s += ",\"size\":" + std::to_string(job.glb.size());
        if (job.state == Job::State::Error) s += ",\"error\":\"" + json_escape(job.error) + "\"";
        return s + "}";
    }

    // DELETE /jobs/{id}: a queued job is cancelled, a finished one is freed; a running job can't
    // be interrupted (trellis_run has no cancel hook). Returns the HTTP status.
    int remove(const std::string& id, std::string& msg) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = jobs_.find(id);
        if (it == jobs_.end()) { msg = "unknown job"; return 404; }
        Job& job = *it->second;
        if (job.state == Job::State::Running) { msg = "job is running and can't be cancelled"; return 409; }
        if (job.state == Job::State::Queued) {
            job.state = Job::State::Cancelled;
            for (auto p = pending_.begin(); p != pending_.end(); ++p)
                if (p->get() == &job) { pending_.erase(p); break; }
        }
        jobs_.erase(it);
        cv_.notify_all();
        return 200;
    }

    // Guards Job::state reads that pair with other fields.
    std::mutex& mutex() { return mu_; }

private:
    void run() {
        for (;;) {
            std::shared_ptr<Job> job;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return stop_ || !pending_.empty(); });
                if (stop_) return;
                job = pending_.front();
                pending_.pop_front();
                job->state = Job::State::Running;
                job->started = std::chrono::steady_clock::now();
            }
            execute(*job);
            {
                std::lock_guard<std::mutex> lk(mu_);
                job->state = job->error.empty() ? Job::State::Done : Job::State::Error;
                job->finished = std::chrono::steady_clock::now();
                prune_locked();
            }
            cv_.notify_all();
        }
    }

    void prune_locked() {
        const auto now = std::chrono::steady_clock::now();
        for (auto it = jobs_.begin(); it != jobs_.end();) {
            const Job& j = *it->second;
            const bool finished = j.state == Job::State::Done || j.state == Job::State::Error;
            if (!j.sync && finished && now - j.finished > kRetention) it = jobs_.erase(it);
            else ++it;
        }
    }

    std::string new_id_locked() {
        static std::mt19937_64 rng{std::random_device{}()};
        char buf[32];
        snprintf(buf, sizeof buf, "%u-%08x", ++counter_, (unsigned)(rng() & 0xffffffffu));
        return buf;
    }

    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::shared_ptr<Job>> pending_;
    std::map<std::string, std::shared_ptr<Job>> jobs_;
    unsigned counter_ = 0;
    bool stop_ = false;
    std::thread worker_;
};

}  // namespace

int main(int argc, char** argv) {
    // Stage progress goes to stdout, which is fully buffered when piped (e.g.
    // under Lemonade's output capture) — keep it line-visible for diagnostics.
    setvbuf(stdout, nullptr, _IONBF, 0);

    trellis::TrellisParams base;
    if (!trellis::parse_args(argc, argv, base)) {
        trellis::print_usage(argv[0], /*server=*/true);
        return base.help ? 0 : 1;
    }

    JobQueue queue;
    httplib::Server svr;

    // Trellis Studio (and any browser client) calls this server from a different
    // origin — a Tauri webview is tauri://localhost / http://tauri.localhost, and a
    // browser-served UI is another port — so every response needs permissive CORS
    // headers, and a multipart POST with non-simple headers may be preflighted with
    // OPTIONS. Applied to every route via the post-routing hook + a catch-all OPTIONS.
    svr.set_post_routing_handler([](const httplib::Request&, httplib::Response& res) {
        res.set_header("Access-Control-Allow-Origin", "*");
        res.set_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS");
        res.set_header("Access-Control-Allow-Headers", "Content-Type");
        res.set_header("Access-Control-Max-Age", "86400");
    });
    svr.Options(R"(.*)", [](const httplib::Request&, httplib::Response& res) {
        res.status = 204;  // headers added by the post-routing handler above
    });

    svr.Get("/health", [](const httplib::Request&, httplib::Response& res) {
        res.set_content("ok", "text/plain");
    });
    svr.Get("/capabilities", [&base](const httplib::Request&, httplib::Response& res) {
        const std::string& M = base.models;
        const bool has_trellis = model_file_exists(M, "ss_flow.gguf") &&
                                 model_file_exists(M, "shape_flow_512.gguf") &&
                                 model_file_exists(M, "shape_dec.gguf");
        const bool has_pixal3d = model_file_exists(M, "pixal3d_ss_flow.gguf") &&
                                 model_file_exists(M, "pixal3d_shape_flow_512.gguf");
        const bool has_d3d_512 = model_file_exists(M, "dinov3_vithplus.gguf") &&
                                 model_file_exists(M, "d3dv3_512.gguf");
        const bool has_d3d_1024 = has_d3d_512 && model_file_exists(M, "d3dv3_1024.gguf");
        const bool has_d3d_1536 = has_d3d_1024 && model_file_exists(M, "d3dv3_1536.gguf");
        const bool has_tex_mesh = model_file_exists(M, "shape_enc.gguf") &&
                                  model_file_exists(M, "tex_dec.gguf") &&
                                  (model_file_exists(M, "tex_flow_512.gguf") || model_file_exists(M, "tex_flow_1024.gguf"));
        const bool has_retopo = retopo_driver_available();
        auto bstr = [](bool v) { return v ? "true" : "false"; };
        std::string body = std::string("{\"multiview\":true,\"models\":{") +
            "\"trellis\":" + bstr(has_trellis) +
            ",\"pixal3d\":" + bstr(has_pixal3d) +
            ",\"direct3d\":" + bstr(has_d3d_512) +
            ",\"direct3d_1024\":" + bstr(has_d3d_1024) +
            ",\"direct3d_1536\":" + bstr(has_d3d_1536) +
            ",\"texture_mesh\":" + bstr(has_tex_mesh) +
            "},\"retopo\":" + bstr(has_retopo) + "}";
        res.set_content(body, "application/json");
    });

    // /generate and /refine: synchronous -- queue the job and hold the connection until it is
    // done. Kept for curl and older clients; a long run can outlast a browser's or proxy's
    // response timeout, which is what /jobs avoids.
    auto run_sync = [&](const httplib::Request& req, httplib::Response& res, bool refine, bool texture = false) {
        auto job = make_job(req, res, base, refine, texture);
        if (!job) return;
        job->sync = true;
        queue.submit(job);
        queue.wait(job);
        if (job->state == Job::State::Cancelled) { json_error(res, 500, "job was cancelled"); return; }
        if (job->state != Job::State::Done) { json_error(res, 500, job->error); return; }
        res.set_content(job->glb.data(), job->glb.size(), "model/gltf-binary");
    };
    svr.Post("/generate", [&](const httplib::Request& req, httplib::Response& res) { run_sync(req, res, false); });
    svr.Post("/refine",   [&](const httplib::Request& req, httplib::Response& res) { run_sync(req, res, true); });
    svr.Post("/texture",  [&](const httplib::Request& req, httplib::Response& res) { run_sync(req, res, false, true); });

    // Asynchronous jobs: POST /jobs takes the /generate form (plus "task"=refine with a "mesh"
    // part for /refine) and answers 202 {"id",...} at once; GET /jobs/{id} reports
    // queued (with position) / running / done / error; GET /jobs/{id}/result returns the GLB;
    // DELETE /jobs/{id} cancels a queued job or frees a finished one.
    svr.Post("/jobs", [&](const httplib::Request& req, httplib::Response& res) {
        bool refine = false, texture = false;
        if (req.has_file("task")) {
            const std::string& t = req.get_file_value("task").content;
            if      (t == "refine")   refine = true;
            else if (t == "texture")  texture = true;
            else if (t != "generate") { json_error(res, 400, "task must be generate, refine or texture"); return; }
        }
        auto job = make_job(req, res, base, refine, texture);
        if (!job) return;
        queue.submit(job);
        res.status = 202;
        res.set_content(queue.status_json(*job), "application/json");
    });
    svr.Get(R"(/jobs/([\w-]+))", [&](const httplib::Request& req, httplib::Response& res) {
        auto job = queue.find(req.matches[1]);
        if (!job) { json_error(res, 404, "unknown job (finished jobs are kept for 60 minutes)"); return; }
        res.set_content(queue.status_json(*job), "application/json");
    });
    svr.Get(R"(/jobs/([\w-]+)/result)", [&](const httplib::Request& req, httplib::Response& res) {
        auto job = queue.find(req.matches[1]);
        if (!job) { json_error(res, 404, "unknown job (finished jobs are kept for 60 minutes)"); return; }
        Job::State st;
        {
            std::lock_guard<std::mutex> lk(queue.mutex());
            st = job->state;
        }
        if (st == Job::State::Error) { json_error(res, 500, job->error); return; }
        if (st != Job::State::Done)  { json_error(res, 409, std::string("job is ") + state_name(st)); return; }
        res.set_content(job->glb.data(), job->glb.size(), "model/gltf-binary");
    });
    svr.Get(R"(/jobs/([\w-]+)/3mf)", [&](const httplib::Request& req, httplib::Response& res) {
        auto job = queue.find(req.matches[1]);
        if (!job) { json_error(res, 404, "unknown job (finished jobs are kept for 60 minutes)"); return; }
        Job::State st;
        {
            std::lock_guard<std::mutex> lk(queue.mutex());
            st = job->state;
        }
        if (st == Job::State::Error) { json_error(res, 500, job->error); return; }
        if (st != Job::State::Done)  { json_error(res, 409, std::string("job is ") + state_name(st)); return; }
        if (job->model_3mf.empty())  { json_error(res, 404, "this job was not submitted with 3mf=on"); return; }
        res.set_content(job->model_3mf.data(), job->model_3mf.size(), "model/3mf");
    });
    svr.Get(R"(/jobs/([\w-]+)/report)", [&](const httplib::Request& req, httplib::Response& res) {
        auto job = queue.find(req.matches[1]);
        if (!job) { json_error(res, 404, "unknown job (finished jobs are kept for 60 minutes)"); return; }
        Job::State st;
        {
            std::lock_guard<std::mutex> lk(queue.mutex());
            st = job->state;
        }
        if (st == Job::State::Error) { json_error(res, 500, job->error); return; }
        if (st != Job::State::Done)  { json_error(res, 409, std::string("job is ") + state_name(st)); return; }
        if (job->report.empty())     { json_error(res, 404, "this job was not submitted with watertight=on"); return; }
        res.set_content(job->report, "application/json");
    });
    svr.Delete(R"(/jobs/([\w-]+))", [&](const httplib::Request& req, httplib::Response& res) {
        std::string msg;
        const int status = queue.remove(req.matches[1], msg);
        if (status != 200) { json_error(res, status, msg); return; }
        res.set_content("{\"ok\":true}", "application/json");
    });

    fprintf(stderr, "[trellis-server] models=%s gpu=%d listening on http://%s:%d\n",
            base.models.c_str(), base.gpu, base.host.c_str(), base.port);
    if (!svr.listen(base.host, base.port)) {
        fprintf(stderr, "[trellis-server] failed to bind %s:%d\n", base.host.c_str(), base.port);
        return 1;
    }
    return 0;
}

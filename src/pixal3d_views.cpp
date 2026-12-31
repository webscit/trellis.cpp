#include "pixal3d_views.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <stdexcept>
#include <utility>

namespace trellis {

namespace {

constexpr double kPi = 3.14159265358979323846;

// ---- a minimal JSON reader: just enough for transforms.json ----
struct Json {
    enum Type { Null, Bool, Number, String, Array, Object } type = Null;
    double num = 0;
    std::string str;
    std::vector<Json> arr;
    std::map<std::string, Json> obj;
    const Json* get(const char* k) const {
        const auto it = obj.find(k);
        return it == obj.end() ? nullptr : &it->second;
    }
};

struct JsonReader {
    const std::string& s;
    size_t i = 0;

    [[noreturn]] void fail(const char* what) const {
        throw std::runtime_error(std::string(what) + " at byte " + std::to_string(i));
    }
    void ws() { while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i; }
    bool eat(char c) { ws(); if (i < s.size() && s[i] == c) { ++i; return true; } return false; }
    void word(const char* w) {
        const std::string t = w;
        if (s.compare(i, t.size(), t) != 0) fail("unexpected token");
        i += t.size();
    }
    unsigned hex4() {
        if (i + 4 > s.size()) fail("bad \\u escape");
        unsigned v = 0;
        for (int k = 0; k < 4; ++k) {
            const char c = s[i++];
            v <<= 4;
            if      (c >= '0' && c <= '9') v |= (unsigned)(c - '0');
            else if (c >= 'a' && c <= 'f') v |= (unsigned)(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= (unsigned)(c - 'A' + 10);
            else fail("bad \\u escape");
        }
        return v;
    }
    static void utf8(std::string& o, unsigned c) {
        if (c < 0x80) o += (char)c;
        else if (c < 0x800) { o += (char)(0xC0 | (c >> 6)); o += (char)(0x80 | (c & 63)); }
        else if (c < 0x10000) { o += (char)(0xE0 | (c >> 12)); o += (char)(0x80 | ((c >> 6) & 63)); o += (char)(0x80 | (c & 63)); }
        else { o += (char)(0xF0 | (c >> 18)); o += (char)(0x80 | ((c >> 12) & 63)); o += (char)(0x80 | ((c >> 6) & 63)); o += (char)(0x80 | (c & 63)); }
    }
    std::string string() {
        std::string o;
        while (i < s.size()) {
            const char c = s[i++];
            if (c == '"') return o;
            if (c != '\\') { o += c; continue; }
            if (i >= s.size()) break;
            switch (s[i++]) {
                case '"': o += '"'; break;   case '\\': o += '\\'; break;  case '/': o += '/'; break;
                case 'b': o += '\b'; break;  case 'f': o += '\f'; break;   case 'n': o += '\n'; break;
                case 'r': o += '\r'; break;  case 't': o += '\t'; break;
                case 'u': {
                    unsigned c1 = hex4();
                    if (c1 >= 0xD800 && c1 < 0xDC00 && s.compare(i, 2, "\\u") == 0) {
                        i += 2;
                        const unsigned c2 = hex4();
                        if (c2 < 0xDC00 || c2 > 0xDFFF) fail("bad surrogate pair");
                        c1 = 0x10000 + ((c1 - 0xD800) << 10) + (c2 - 0xDC00);
                    }
                    utf8(o, c1);
                    break;
                }
                default: fail("bad escape");
            }
        }
        fail("unterminated string");
    }
    Json value(int depth) {
        if (depth > 32) fail("nesting too deep");
        ws();
        if (i >= s.size()) fail("unexpected end");
        Json j;
        const char c = s[i];
        if (c == '{') {
            ++i; j.type = Json::Object;
            if (eat('}')) return j;
            do {
                if (!eat('"')) fail("expected a key");
                std::string k = string();
                if (!eat(':')) fail("expected ':'");
                j.obj[k] = value(depth + 1);
            } while (eat(','));
            if (!eat('}')) fail("expected '}'");
        } else if (c == '[') {
            ++i; j.type = Json::Array;
            if (eat(']')) return j;
            do j.arr.push_back(value(depth + 1)); while (eat(','));
            if (!eat(']')) fail("expected ']'");
        } else if (c == '"') {
            ++i; j.type = Json::String; j.str = string();
        } else if (c == 't') { word("true");  j.type = Json::Bool; j.num = 1; }
        else if (c == 'f')   { word("false"); j.type = Json::Bool; }
        else if (c == 'n')   { word("null"); }
        else {
            if (c != '-' && (c < '0' || c > '9')) fail("unexpected character");
            char* end = nullptr;
            j.type = Json::Number;
            j.num = std::strtod(s.c_str() + i, &end);
            i = (size_t)(end - s.c_str());
        }
        return j;
    }
};

Mat4 mul(const Mat4& a, const Mat4& b) {
    Mat4 r{};
    for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) for (int k = 0; k < 4; ++k)
        r[i * 4 + j] += a[i * 4 + k] * b[k * 4 + j];
    return r;
}

// Inverse of an affine matrix (last row 0 0 0 1).
Mat4 affine_inverse(const Mat4& m) {
    const double a = m[0], b = m[1], c = m[2], d = m[4], e = m[5], f = m[6], g = m[8], h = m[9], k = m[10];
    const double det = a * (e * k - f * h) - b * (d * k - f * g) + c * (d * h - e * g);
    if (!std::isfinite(det) || std::fabs(det) < 1e-9)
        throw std::invalid_argument("pixal3d: a view's transform_matrix is not invertible");
    Mat4 r{};
    r[0] = (e * k - f * h) / det; r[1] = (c * h - b * k) / det; r[2]  = (b * f - c * e) / det;
    r[4] = (f * g - d * k) / det; r[5] = (a * k - c * g) / det; r[6]  = (c * d - a * f) / det;
    r[8] = (d * h - e * g) / det; r[9] = (b * g - a * h) / det; r[10] = (a * e - b * d) / det;
    for (int i = 0; i < 3; ++i)
        r[i * 4 + 3] = -(r[i * 4] * m[3] + r[i * 4 + 1] * m[7] + r[i * 4 + 2] * m[11]);
    r[15] = 1;
    return r;
}

double distance_of(const Mat4& c2w) {
    return std::sqrt(c2w[3] * c2w[3] + c2w[7] * c2w[7] + c2w[11] * c2w[11]);
}

Mat4 front_view(double distance) {
    return { 1, 0, 0, 0,   0, 0, -1, -distance,   0, 1, 0, 0,   0, 0, 0, 1 };
}

}  // namespace

Mat4 pixal3d_orbit_c2w(double az_deg, double el_deg, double distance) {
    const double a = az_deg * kPi / 180.0, e = el_deg * kPi / 180.0;
    const double ca = std::cos(a), sa = std::sin(a), ce = std::cos(e), se = std::sin(e);
    // Columns: right, up, back (the direction from the origin to the camera). up = back x right.
    return { ca, -sa * se, sa * ce,  distance * sa * ce,
             sa,  ca * se, -ca * ce, -distance * ca * ce,
             0,   ce,      se,       distance * se,
             0,   0,       0,        1 };
}

PosedRig pixal3d_orbit_rig(const std::vector<ViewSpec>& views, float camera_angle_x,
                           float mesh_scale, int extend_pixel) {
    const double d = kPixal3dMvMargin * (double)pixal3d_camera(camera_angle_x, mesh_scale, 512, extend_pixel).distance;
    PosedRig rig;
    rig.mesh_scale = mesh_scale;
    for (const ViewSpec& v : views)
        rig.views.push_back({ v.image, pixal3d_orbit_c2w(v.az_deg, v.el_deg, d), camera_angle_x });
    return rig;
}

bool parse_transforms(const std::string& json, const std::string& base_dir, PosedRig& out, std::string& error) {
    auto fail = [&](const std::string& m) { error = "transforms.json: " + m; return false; };
    Json root;
    try {
        JsonReader r{ json };
        root = r.value(0);
        r.ws();
        if (r.i != json.size()) r.fail("trailing data");
    } catch (const std::exception& e) { return fail(e.what()); }

    const Json* frames = root.get("frames");
    if (!frames || frames->type != Json::Array || frames->arr.empty()) return fail("needs a non-empty \"frames\" array");
    PosedRig rig;
    if (const Json* ms = root.get("mesh_scale")) {
        rig.mesh_scale = (float)ms->num;
        if (ms->type != Json::Number || !std::isfinite(rig.mesh_scale) || rig.mesh_scale <= 0)
            return fail("mesh_scale must be a positive number");
    }
    for (size_t n = 0; n < frames->arr.size(); ++n) {
        const Json& fr = frames->arr[n];
        const std::string at = "frame " + std::to_string(n) + ": ";
        PosedView v;
        const Json* fp = fr.get("file_path");
        if (!fp || fp->type != Json::String || fp->str.empty()) return fail(at + "missing \"file_path\"");
        v.image = (std::filesystem::path(base_dir) / fp->str).string();
        const Json* fov = fr.get("camera_angle_x");
        if (!fov) fov = root.get("camera_angle_x");
        if (!fov || fov->type != Json::Number || !(fov->num > 0 && fov->num < kPi))
            return fail(at + "needs a \"camera_angle_x\" in radians (per frame or at the top level)");
        v.camera_angle_x = (float)fov->num;
        const Json* tm = fr.get("transform_matrix");
        bool ok = tm && tm->type == Json::Array && tm->arr.size() == 4;
        for (int i = 0; ok && i < 4; ++i) {
            const Json& row = tm->arr[i];
            ok = row.type == Json::Array && row.arr.size() == 4;
            for (int j = 0; ok && j < 4; ++j) {
                ok = row.arr[j].type == Json::Number && std::isfinite(row.arr[j].num);
                v.c2w[i * 4 + j] = row.arr[j].num;
            }
        }
        if (!ok) return fail(at + "\"transform_matrix\" must be a 4x4 array of numbers");
        if (std::fabs(v.c2w[12]) + std::fabs(v.c2w[13]) + std::fabs(v.c2w[14]) + std::fabs(v.c2w[15] - 1) > 1e-6)
            return fail(at + "the last row of \"transform_matrix\" must be 0 0 0 1");
        rig.views.push_back(std::move(v));
    }
    try { (void)pixal3d_rig_cameras(rig); }
    catch (const std::exception& e) { return fail(e.what()); }
    out = std::move(rig);
    return true;
}

bool load_transforms(const std::string& path, PosedRig& out, std::string& error) {
    std::filesystem::path p(path);
    std::error_code ec;
    if (std::filesystem::is_directory(p, ec)) p /= "transforms.json";
    std::ifstream f(p, std::ios::binary);
    if (!f) { error = "cannot open " + p.string(); return false; }
    const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    return parse_transforms(text, p.parent_path().string(), out, error);
}

std::vector<CameraParams> pixal3d_rig_cameras(const PosedRig& rig) {
    std::vector<CameraParams> cams;
    if (rig.views.empty()) return cams;
    const double d0 = distance_of(rig.views[0].c2w);
    if (!std::isfinite(d0) || d0 <= 0) throw std::invalid_argument("pixal3d: the main view's camera is at the origin");
    const Mat4 snap = mul(front_view(d0), affine_inverse(rig.views[0].c2w));
    for (const PosedView& v : rig.views) {
        const Mat4 w2c = affine_inverse(mul(snap, v.c2w));
        CameraParams c;
        c.camera_angle_x = v.camera_angle_x;
        c.distance       = (float)distance_of(v.c2w);
        c.mesh_scale     = rig.mesh_scale;
        c.posed          = true;
        std::copy(w2c.begin(), w2c.begin() + 12, c.w2c.begin());
        cams.push_back(c);
    }
    return cams;
}

double pixal3d_main_view_deviation(const PosedRig& rig) {
    if (rig.views.empty()) return 0;
    const Mat4 f = front_view(distance_of(rig.views[0].c2w));
    double m = 0;
    for (int i = 0; i < 16; ++i) m = std::max(m, std::fabs(f[i] - rig.views[0].c2w[i]));
    return m;
}

float pixal3d_padded_fov(float camera_angle_x, int W, int side) {
    if (side <= W) return camera_angle_x;
    return 2.0f * std::atan(std::tan(camera_angle_x * 0.5f) * (float)side / (float)W);
}

} // namespace trellis

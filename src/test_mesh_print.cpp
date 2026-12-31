// 3D-print readiness tests (docs/spec/32-print-ready.md). CPU only, no models.
//
//   trellis-test-mesh-print [mesh.glb]
//
// Synthetic cases: the audit's defect counts, the solid remesh against the shapes that break
// the plain one (an inner shell, internal geometry, a small hole, an open sheet), the flat
// base, the topology-preserving decimation, the repair pass and the 3MF package. With a mesh
// argument it also runs the full path on that file and requires a watertight result.
#include "mesh_io.h"
#include "mesh_print.h"
#include "remesh_dc.h"
#include "tri_bvh.h"
#include "uv_bake.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <random>
#include <string>
#include <vector>

using namespace trellis;

static int g_fail = 0;
#define CHECK(cond, ...) do { if (!(cond)) { ++g_fail; fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); } } while (0)

// Axis-aligned box, outward wound. `skip` drops one of the 6 sides (0 = -x .. 5 = +z).
static void add_box(Mesh& m, const float lo[3], const float hi[3], int skip = -1) {
    const int base = m.V();
    for (int i = 0; i < 8; ++i) {
        m.verts.push_back(i & 1 ? hi[0] : lo[0]);
        m.verts.push_back(i & 2 ? hi[1] : lo[1]);
        m.verts.push_back(i & 4 ? hi[2] : lo[2]);
    }
    static const int quads[6][4] = {{0, 4, 6, 2}, {1, 3, 7, 5}, {0, 1, 5, 4}, {2, 6, 7, 3}, {0, 2, 3, 1}, {4, 5, 7, 6}};
    for (int q = 0; q < 6; ++q) {
        if (q == skip) continue;
        const int* v = quads[q];
        for (int k : {0, 1, 2, 0, 2, 3}) m.faces.push_back(base + v[k]);
    }
}

static Mesh box(float half, int skip = -1) {
    Mesh m;
    const float lo[3] = {-half, -half, -half}, hi[3] = {half, half, half};
    add_box(m, lo, hi, skip);
    return m;
}

// A 0.6 x 0.6 sheet with no thickness: lying in z = 0, or standing in y = 0.
static Mesh flat_sheet(bool vertical) {
    Mesh m;
    const float o = 0.3f;
    const float p[4][2] = {{-o, -o}, {o, -o}, {o, o}, {-o, o}};
    for (const auto& q : p) {
        const float v[3] = {q[0], vertical ? 0.0f : q[1], vertical ? q[1] : 0.0f};
        m.verts.insert(m.verts.end(), v, v + 3);
    }
    m.faces = {0, 1, 2, 0, 2, 3};
    return m;
}

// A rectangle in the plane `axis` = c with a rectangular hole: four quads between the
// outer (lo, hi) and inner (ilo, ihi) rectangles, in the two other axes' order.
static void add_frame(Mesh& m, int axis, float c, const float lo[2], const float hi[2], const float ilo[2], const float ihi[2]) {
    const int a = (axis + 1) % 3, b = (axis + 2) % 3;
    const float ring[8][2] = {{lo[0], lo[1]}, {hi[0], lo[1]}, {hi[0], hi[1]}, {lo[0], hi[1]},
                              {ilo[0], ilo[1]}, {ihi[0], ilo[1]}, {ihi[0], ihi[1]}, {ilo[0], ihi[1]}};
    const int base = m.V();
    for (const auto& p : ring) {
        float v[3];
        v[axis] = c; v[a] = p[0]; v[b] = p[1];
        m.verts.insert(m.verts.end(), v, v + 3);
    }
    for (int i = 0; i < 4; ++i) {
        const int j = (i + 1) % 4;
        for (int k : {i, j, 4 + j, i, 4 + j, 4 + i}) m.faces.push_back(base + k);
    }
}

// Extent along `axis` of the vertices whose x lies in [x0, x1]: the thickness of a bar
// running along x, measured on a slice across it.
static float slice_extent(const Mesh& m, float x0, float x1, int axis) {
    float lo = 1e30f, hi = -1e30f;
    for (int v = 0; v < m.V(); ++v) {
        const float* p = &m.verts[3 * (size_t)v];
        if (p[0] < x0 || p[0] > x1) continue;
        lo = std::fmin(lo, p[axis]); hi = std::fmax(hi, p[axis]);
    }
    return hi > lo ? hi - lo : 0.0f;
}

// One part of a ZIP written by write_3mf, inflated (stb_image's decoder): walks the local
// headers. Empty when the part is missing.
extern "C" char* stbi_zlib_decode_noheader_malloc(const char* buffer, int len, int* outlen);
static std::string zip_part(const std::string& zip, const std::string& name) {
    auto u16 = [&](size_t o) { return (uint32_t)(unsigned char)zip[o] | (uint32_t)(unsigned char)zip[o + 1] << 8; };
    auto u32 = [&](size_t o) { return u16(o) | u16(o + 2) << 16; };
    for (size_t o = 0; o + 30 <= zip.size() && u32(o) == 0x04034b50u;) {
        const uint32_t method = u16(o + 8), packed = u32(o + 18), size = u32(o + 22), nlen = u16(o + 26), xlen = u16(o + 28);
        const size_t data = o + 30 + nlen + xlen;
        if (zip.compare(o + 30, nlen, name) == 0) {
            if (method == 0) return zip.substr(data, size);
            int length = 0;
            // stb's decoder fails when its bit reader runs past the end; the next header is slack
            const int slack = (int)std::min<size_t>(8, zip.size() - data - packed);
            char* raw = stbi_zlib_decode_noheader_malloc(zip.data() + data, (int)packed + slack, &length);
            std::string text = raw ? std::string(raw, (size_t)length) : std::string();
            free(raw);
            return text;
        }
        o = data + packed;
    }
    return {};
}
static size_t count_of(const std::string& text, const std::string& what) {
    size_t n = 0;
    for (size_t at = text.find(what); at != std::string::npos; at = text.find(what, at + 1)) ++n;
    return n;
}

// A cube whose six faces each sample their own block of a 48x48 texture (3 x 2 blocks of 16 x
// 24 texels), UV-split per face like an unwrap: 24 vertices, 12 triangles.
static const unsigned char kFaceColours[6][3] = {{220, 30, 30}, {30, 200, 40}, {40, 60, 220}, {240, 220, 40}, {250, 250, 250}, {40, 40, 40}};
static void coloured_cube(Mesh& m, std::vector<float>& uv, std::vector<unsigned char>& rgba) {
    static const int quads[6][4] = {{0, 4, 6, 2}, {1, 3, 7, 5}, {0, 1, 5, 4}, {2, 6, 7, 3}, {0, 2, 3, 1}, {4, 5, 7, 6}};
    for (int q = 0; q < 6; ++q) {
        const float u0 = (q % 3) / 3.0f, v0 = (q / 3) / 2.0f;
        for (int k = 0; k < 4; ++k) {
            const int i = quads[q][k];
            for (int a = 0; a < 3; ++a) m.verts.push_back(i >> a & 1 ? 0.3f : -0.3f);
            uv.push_back(u0 + (k == 1 || k == 2 ? 0.25f : 0.083f));
            uv.push_back(v0 + (k >= 2 ? 0.4f : 0.1f));
        }
        for (int k : {0, 1, 2, 0, 2, 3}) m.faces.push_back(4 * q + k);
    }
    rgba.assign(48 * 48 * 4, 255);
    for (int y = 0; y < 48; ++y)
        for (int x = 0; x < 48; ++x)
            for (int c = 0; c < 3; ++c) rgba[4 * (y * 48 + x) + c] = kFaceColours[(y / 24) * 3 + x / 16][c];
}

// A 20 x 20 grid of separate quads (0.05 apart, so 5 mm at 100 mm) in z = 0, every quad red
// except the ones listed, which take the given texel colour index (0 red, 1 blue, 2 green).
static void speck_sheet(Mesh& m, std::vector<float>& uv, std::vector<unsigned char>& rgba,
                        const std::vector<std::array<int, 3>>& specks) {
    rgba.assign(4 * 4 * 4, 255);
    const unsigned char cols[3][3] = {{220, 30, 30}, {40, 60, 220}, {30, 200, 40}};
    for (int i = 0; i < 3; ++i) for (int c = 0; c < 3; ++c) rgba[4 * i + c] = cols[i][c];   // texels (0..2, 0)
    for (int j = 0; j < 20; ++j)
        for (int i = 0; i < 20; ++i) {
            int colour = 0;
            for (const auto& s : specks) if (s[0] == i && s[1] == j) colour = s[2];
            const int base = m.V();
            for (int k = 0; k < 4; ++k) {
                m.verts.push_back((i + (k == 1 || k == 2)) * 0.05f);
                m.verts.push_back((j + (k >= 2)) * 0.05f);
                m.verts.push_back(0.0f);
                uv.push_back((colour + 0.5f) / 4); uv.push_back(0.5f / 4);
            }
            for (int k : {0, 1, 2, 0, 2, 3}) m.faces.push_back(base + k);
        }
}

static MeshAudit audit(const Mesh& m) { return audit_mesh(m.verts.data(), m.V(), m.faces.data(), m.F()); }

// An Orca paint_color string -> the 0-based slots of the 4^depth leaves of a uniform depth-`depth`
// subdivision (TriangleSelector child order). Written from Orca's reader, independently of the
// encoder: the string is read from its end, each hex digit gives 4 bits (2^j first); per node a
// nibble: split sides in bits 0-1, then the state / special side; a leaf state 0b11 means one
// more nibble (state - 3), 0xF meaning a second one (state - 18); a split node's children come
// as 3, 2, 1, 0. Only three-side splits are expected. False on anything malformed.
static bool decode_paint(const std::string& code, int depth, std::vector<uint8_t>& leaves) {
    std::vector<bool> bits;
    for (auto it = code.crbegin(); it != code.crend(); ++it) {
        const char ch = *it;
        int d = ch >= '0' && ch <= '9' ? ch - '0' : ch >= 'A' && ch <= 'F' ? 10 + ch - 'A' : -1;
        if (d < 0) return false;
        for (int i = 0; i < 4; ++i) bits.push_back(d >> i & 1);
    }
    size_t at = 0;
    auto nibble = [&](int& v) {
        if (at + 4 > bits.size()) return false;
        v = 0;
        for (int i = 0; i < 4; ++i) v |= (int)bits[at++] << i;
        return true;
    };
    leaves.assign((size_t)1 << (2 * depth), 0xFF);
    std::function<bool(size_t, size_t, int)> node = [&](size_t first, size_t n, int d) {
        int c = 0;
        if (!nibble(c)) return false;
        if ((c & 3) == 0) {
            int state = c >> 2;
            if (state == 3) {
                int x = 0;
                if (!nibble(x)) return false;
                if (x == 15) { if (!nibble(x)) return false; state = x + 18; } else state = x + 3;
            }
            if (state < 1) return false;
            std::fill(leaves.begin() + first, leaves.begin() + first + n, (uint8_t)(state - 1));
            return true;
        }
        if ((c & 3) != 3 || d == 0) return false;
        for (int child = 3; child >= 0; --child)
            if (!node(first + child * (n / 4), n / 4, d - 1)) return false;
        return true;
    };
    return node(0, leaves.size(), depth) && std::none_of(leaves.begin(), leaves.end(), [](uint8_t s) { return s == 0xFF; });
}

static Mesh remesh(const Mesh& m, int res, const RemeshOptions& options) {
    const TriBvh bvh = TriBvh::build(m.verts.data(), m.V(), m.faces.data(), m.F());
    return remesh_narrow_band_dc(m.verts.data(), m.V(), m.faces.data(), m.F(), bvh, res, options);
}

int main(int argc, char** argv) {
    const int res = 64;
    const float cell = (res + 3.0f) / res / res;   // band 1
    RemeshOptions solid;
    solid.solid = true;

    {   // audit: a closed box is watertight; without its lid it has a 4-edge hole.
        const MeshAudit closed = audit(box(0.3f));
        CHECK(closed.watertight() && closed.components == 1, "closed box: %s", audit_summary(closed).c_str());
        CHECK(std::fabs(closed.volume - 0.216) < 1e-5 && std::fabs(closed.area - 2.16) < 1e-5, "box volume %g area %g", closed.volume, closed.area);
        const MeshAudit open = audit(box(0.3f, 5));
        CHECK(!open.watertight() && open.boundary_edges == 4, "open box boundary %lld", (long long)open.boundary_edges);
        Mesh inside_out = box(0.3f);
        for (size_t f = 0; f < inside_out.faces.size(); f += 3) std::swap(inside_out.faces[f + 1], inside_out.faces[f + 2]);
        CHECK(audit(inside_out).inverted_components == 1 && !audit(inside_out).watertight(), "inside-out box not flagged");
        Mesh pinch = box(0.1f);   // two boxes sharing one corner vertex
        const float lo[3] = {0.1f, 0.1f, 0.1f}, hi[3] = {0.3f, 0.3f, 0.3f};
        add_box(pinch, lo, hi);
        weld_exact(pinch.verts, pinch.faces);
        CHECK(audit(pinch).nonmanifold_vertices == 1, "pinch vertices %lld", (long long)audit(pinch).nonmanifold_vertices);
    }

    {   // The plain remesh of a closed box is two shells (outer skin + inner cavity wall);
        // the solid remesh is one, and its volume is the box grown by eps.
        const Mesh b = box(0.3f);
        RemeshOptions plain;
        Mesh shell = remesh(b, res, plain);
        clean_mesh(shell.V(), shell.faces);
        CHECK(audit(shell).components == 2, "plain remesh shells %d", audit(shell).components);
        const Mesh s = remesh(b, res, solid);
        const MeshAudit a = audit(s);
        CHECK(a.watertight() && a.components == 1 && a.nonmanifold_vertices == 0, "solid box: %s", audit_summary(a).c_str());
        const double grown = std::pow(0.6 + 2.0 * cell, 3.0);   // upper bound: rounded edges cut a little
        CHECK(a.volume > 0.216 && a.volume < grown * 1.001, "solid box volume %g (box 0.216, grown %g)", a.volume, grown);
        CHECK(a.volume > 0.9 * grown, "solid box volume %g is hollow (grown %g)", a.volume, grown);
    }

    {   // Internal geometry and a hole narrower than 2*eps both vanish into the solid.
        Mesh m = box(0.3f);
        const float lo[3] = {-0.1f, -0.1f, -0.1f}, hi[3] = {0.1f, 0.1f, 0.1f};
        add_box(m, lo, hi);   // a box floating inside
        const float tiny = 0.6f * cell;   // pinhole in the lid: a missing sliver quad
        // rebuild the lid as a frame around a tiny square hole
        Mesh holed;
        add_box(holed, std::array<float, 3>{-0.3f, -0.3f, -0.3f}.data(), std::array<float, 3>{0.3f, 0.3f, 0.3f}.data(), 5);
        const float z = 0.3f, o = 0.3f;
        const float ring[8][2] = {{-o, -o}, {o, -o}, {o, o}, {-o, o}, {-tiny, -tiny}, {tiny, -tiny}, {tiny, tiny}, {-tiny, tiny}};
        const int base = holed.V();
        for (const auto& p : ring) { holed.verts.push_back(p[0]); holed.verts.push_back(p[1]); holed.verts.push_back(z); }
        for (int i = 0; i < 4; ++i) {
            const int j = (i + 1) % 4;
            for (int k : {i, j, 4 + j, i, 4 + j, 4 + i}) holed.faces.push_back(base + k);
        }
        add_box(holed, lo, hi);
        weld_exact(holed.verts, holed.faces);
        CHECK(audit(holed).boundary_edges == 4, "pinhole fixture boundary %lld", (long long)audit(holed).boundary_edges);
        for (const Mesh* in : {&m, &holed}) {
            const MeshAudit a = audit(remesh(*in, res, solid));
            CHECK(a.watertight() && a.components == 1, "internal/pinhole: %s", audit_summary(a).c_str());
            CHECK(a.volume > 0.216, "internal/pinhole volume %g: the cavity was not filled", a.volume);
        }
    }

    {   // A box without its lid is a real opening: the flood enters and the result is a closed
        // thin-walled cup, about 2*eps thick.
        const MeshAudit a = audit(remesh(box(0.3f, 5), res, solid));
        CHECK(a.watertight() && a.components == 1, "open cup: %s", audit_summary(a).c_str());
        const double wall = 5 * 0.36 * 2.0 * cell;
        CHECK(a.volume > 0.5 * wall && a.volume < 2.0 * wall, "cup volume %g, expected about %g", a.volume, wall);
    }

    {   // A torn surface: a 0.12 hole in the lid (wider than any tear measured on decoded
        // models, about 0.1 of the grid, and narrower than the open ball). The flood alone walks in (a cup);
        // the openness vote caps the tear and the box is solid again. A shallow tray, whose
        // floor sees the sky in every upward direction, must stay a tray.
        Mesh torn;
        add_box(torn, std::array<float, 3>{-0.3f, -0.3f, -0.3f}.data(), std::array<float, 3>{0.3f, 0.3f, 0.3f}.data(), 5);
        const int base = torn.V();   // lid with a 0.2 x 0.2 hole in the middle
        const float o = 0.3f, h = 0.06f;
        const float ring[8][2] = {{-o, -o}, {o, -o}, {o, o}, {-o, o}, {-h, -h}, {h, -h}, {h, h}, {-h, h}};
        for (const auto& p : ring) { torn.verts.push_back(p[0]); torn.verts.push_back(p[1]); torn.verts.push_back(0.3f); }
        for (int i = 0; i < 4; ++i) {
            const int j = (i + 1) % 4;
            for (int k : {i, j, 4 + j, i, 4 + j, 4 + i}) torn.faces.push_back(base + k);
        }
        weld_exact(torn.verts, torn.faces);
        RemeshOptions sealing = solid;
        sealing.seal = 3;
        const MeshAudit leaky = audit(remesh(torn, res, solid));
        const MeshAudit capped = audit(remesh(torn, res, sealing));
        CHECK(leaky.watertight() && leaky.volume < 0.08, "flood-only torn box: %s", audit_summary(leaky).c_str());
        CHECK(capped.watertight() && capped.components == 1 && capped.volume > 0.9 * 0.216,
              "sealed torn box: %s", audit_summary(capped).c_str());

        // Cap smoothing only moves vertices the field does not determine: the capped box is
        // still closed, its volume barely changes, and the cap (the lowest points under
        // the torn lid) is no rougher than before.
        RemeshOptions rough = sealing;
        rough.smooth_caps = false;
        const Mesh smooth_mesh = remesh(torn, res, sealing), rough_mesh = remesh(torn, res, rough);
        auto cap_spread = [](const Mesh& m) {
            float lo = 1e30f, hi = -1e30f;
            for (int v = 0; v < m.V(); ++v) {
                const float* p = &m.verts[3 * (size_t)v];
                if (std::fabs(p[0]) > 0.06f || std::fabs(p[1]) > 0.06f || p[2] < 0.0f) continue;
                lo = std::fmin(lo, p[2]); hi = std::fmax(hi, p[2]);
            }
            return hi - lo;
        };
        CHECK(smooth_mesh.F() == rough_mesh.F(), "smoothing changed the connectivity");
        CHECK(std::fabs(audit(smooth_mesh).volume - audit(rough_mesh).volume) < 0.02 * 0.216, "smoothing moved the volume: %g vs %g",
              audit(smooth_mesh).volume, audit(rough_mesh).volume);
        CHECK(cap_spread(smooth_mesh) <= cap_spread(rough_mesh) + 1e-6f, "cap spread %g after smoothing, %g before",
              cap_spread(smooth_mesh), cap_spread(rough_mesh));

        Mesh tray;
        add_box(tray, std::array<float, 3>{-0.3f, -0.3f, -0.05f}.data(), std::array<float, 3>{0.3f, 0.3f, 0.05f}.data(), 5);
        const MeshAudit open_tray = audit(remesh(tray, res, sealing));
        const double slab = 0.6 * 0.6 * 0.1;
        CHECK(open_tray.watertight() && open_tray.volume < 0.6 * slab, "tray was filled: volume %g of slab %g", open_tray.volume, slab);

        // Vessels. A deep cup's floor sees the sky through one narrow cone only, so the vote
        // shuts it like the inside of a torn figurine and the cup comes out filled. With the
        // open ball the mouth, wider than any tear, lets it back out: the cup stays hollow,
        // also with a tear in its side, while the torn box and the tray do not change.
        RemeshOptions vessel = sealing;
        vessel.open_ball_cells = open_ball_cells_for(res);
        const float clo[3] = {-0.15f, -0.15f, -0.40f}, chi[3] = {0.15f, 0.15f, 0.35f};
        Mesh cup;
        add_box(cup, clo, chi, 5);
        const double full = 0.3 * 0.3 * 0.75;
        const MeshAudit filled_cup = audit(remesh(cup, res, sealing)), hollow_cup = audit(remesh(cup, res, vessel));
        CHECK(filled_cup.watertight() && filled_cup.volume > 0.8 * full, "the vote alone no longer fills the deep cup (%g of %g): fixture too shallow",
              filled_cup.volume, full);
        CHECK(hollow_cup.watertight() && hollow_cup.components == 1 && hollow_cup.volume < 0.6 * full, "deep cup was filled: %s (full %g)",
              audit_summary(hollow_cup).c_str(), full);
        Mesh torn_cup;   // the same cup with a 0.08 tear low in its -x side
        add_box(torn_cup, clo, chi, 5);
        torn_cup.faces.erase(torn_cup.faces.begin(), torn_cup.faces.begin() + 6);   // drop the -x side ...
        add_frame(torn_cup, 0, -0.15f, std::array<float, 2>{-0.15f, -0.40f}.data(), std::array<float, 2>{0.15f, 0.35f}.data(),
                  std::array<float, 2>{-0.04f, -0.30f}.data(), std::array<float, 2>{0.04f, -0.22f}.data());   // ... and put it back torn
        const MeshAudit torn_hollow = audit(remesh(torn_cup, res, vessel));
        CHECK(torn_hollow.watertight() && torn_hollow.components == 1 && torn_hollow.volume < 0.6 * full, "torn cup: %s",
              audit_summary(torn_hollow).c_str());
        const MeshAudit torn_box = audit(remesh(torn, res, vessel)), tray_vessel = audit(remesh(tray, res, vessel));
        CHECK(torn_box.watertight() && torn_box.components == 1 && std::fabs(torn_box.volume - capped.volume) < 0.01 * capped.volume,
              "the open ball changed the torn box: %g vs %g", torn_box.volume, capped.volume);
        CHECK(tray_vessel.watertight() && std::fabs(tray_vessel.volume - open_tray.volume) < 0.05 * open_tray.volume,
              "the open ball changed the tray: %g vs %g", tray_vessel.volume, open_tray.volume);
    }

    {   // Necks. Two thick blocks joined by a short bar thinner than the target: the bar is too
        // short for the thin-wall rule (every point of it is near thick material), so only the
        // neck rule grows it, to about the target diameter. Joined instead by a plate as wide
        // as the blocks, they are not bridged: the joint's cross-section is large.
        const float neck = 12.0f;   // cells
        RemeshOptions wall = solid;
        wall.min_wall_cells = 6.0f;
        RemeshOptions necks = wall;
        necks.min_neck_cells = neck;
        Mesh bell;
        add_box(bell, std::array<float, 3>{-0.40f, -0.17f, -0.17f}.data(), std::array<float, 3>{-0.06f, 0.17f, 0.17f}.data());
        add_box(bell, std::array<float, 3>{0.06f, -0.17f, -0.17f}.data(), std::array<float, 3>{0.40f, 0.17f, 0.17f}.data());
        add_box(bell, std::array<float, 3>{-0.08f, -0.03f, -0.03f}.data(), std::array<float, 3>{0.08f, 0.03f, 0.03f}.data());
        const Mesh thin = remesh(bell, res, wall), thick = remesh(bell, res, necks);
        const float t0 = slice_extent(thin, -0.02f, 0.02f, 1) / cell, t1 = slice_extent(thick, -0.02f, 0.02f, 1) / cell;
        const float u1 = slice_extent(thick, -0.02f, 0.02f, 2) / cell;
        printf("neck fixture: bar %.1f cells thick with the thin-wall rule alone, %.1f x %.1f with the neck rule (target %.0f)\n", t0, t1, u1, neck);
        CHECK(t0 < 0.7f * neck, "the bar is already %g cells thick without the neck rule: fixture too thick", t0);
        CHECK(audit(thick).watertight() && audit(thick).components == 1 && t1 > 0.8f * neck && u1 > 0.8f * neck && t1 < 1.6f * neck,
              "neck grown to %g x %g cells (target %g, was %g): %s", t1, u1, neck, t0, audit_summary(audit(thick)).c_str());

        Mesh plated;
        add_box(plated, std::array<float, 3>{-0.40f, -0.40f, -0.17f}.data(), std::array<float, 3>{-0.06f, 0.40f, 0.17f}.data());
        add_box(plated, std::array<float, 3>{0.06f, -0.40f, -0.17f}.data(), std::array<float, 3>{0.40f, 0.40f, 0.17f}.data());
        add_box(plated, std::array<float, 3>{-0.08f, -0.40f, -0.02f}.data(), std::array<float, 3>{0.08f, 0.40f, 0.02f}.data());
        const double p0 = audit(remesh(plated, res, wall)).volume, p1 = audit(remesh(plated, res, necks)).volume;
        CHECK(std::fabs(p1 - p0) < 0.01 * p0, "a wide plate was bridged as a neck: volume %g vs %g", p1, p0);
        const double b0 = audit(remesh(box(0.3f), res, wall)).volume, b1 = audit(remesh(box(0.3f), res, necks)).volume;
        CHECK(std::fabs(b1 - b0) < 0.001 * b0, "a thick box changed under min_neck_cells: %g vs %g", b1, b0);
    }

    // Flat base: the bottom 25 % goes, the cut is one exact plane, the solid stays closed.
    // On every axis: TRELLIS grids are z-up, Pixal3D's are y-up until the final rotation.
    for (int axis = 0; axis < 3; ++axis) {
        RemeshOptions cut = solid;
        cut.base_axis = axis;
        cut.base_plane = -0.3f + 0.25f * 0.6f;
        const Mesh s = remesh(box(0.3f), res, cut);
        const MeshAudit a = audit(s);
        CHECK(a.watertight() && a.components == 1, "flat base, axis %d: %s", axis, audit_summary(a).c_str());
        CHECK(std::fabs(a.bbox_min[axis] - cut.base_plane) < cell, "axis %d: base at %g, plane %g", axis, a.bbox_min[axis], cut.base_plane);
        for (int other = 0; other < 3; ++other)
            if (other != axis) CHECK(a.bbox_min[other] < -0.3f, "axis %d: side %d was cut too", axis, other);
        int on_plane = 0;
        for (int v = 0; v < s.V(); ++v) on_plane += s.verts[3 * v + axis] == a.bbox_min[axis];
        CHECK(on_plane > 1000, "axis %d: only %d vertices on the base plane", axis, on_plane);
        const double expect = std::pow(0.6 + 2.0 * cell, 2.0) * (0.3 + cell - a.bbox_min[axis]);
        CHECK(a.volume > 0.95 * expect && a.volume < 1.001 * expect, "axis %d: cut volume %g, expected %g", axis, a.volume, expect);
    }

    {   // The whole path, decimated hard: still one closed manifold.
        PrintOptions options;
        options.res = res;
        options.faces = 2000;
        Mesh m = box(0.3f);
        const float lo[3] = {-0.05f, -0.05f, 0.3f}, hi[3] = {0.05f, 0.05f, 0.45f};
        add_box(m, lo, hi);   // a post on top, overlapping surfaces
        const Mesh out = make_printable(m, options);
        const MeshAudit a = audit(out);
        CHECK(a.watertight() && a.components == 1 && a.nonmanifold_vertices == 0, "make_printable: %s", audit_summary(a).c_str());
        CHECK(out.F() <= 2400 && out.F() > 100, "decimated to %d faces", out.F());

        // 3MF: a ZIP whose model part lists every vertex and triangle; textured adds a PNG.
        const auto dir = std::filesystem::temp_directory_path();
        const std::string plain = (dir / "trellis-test-print.3mf").string();
        CHECK(write_3mf(plain.c_str(), out.verts.data(), out.V(), out.faces.data(), out.F(), 80.0f), "write_3mf");
        std::ifstream file(plain, std::ios::binary);
        const std::string bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        CHECK(bytes.size() > 200 && bytes.compare(0, 4, "PK\x03\x04") == 0, "3mf is not a zip (%zu bytes)", bytes.size());
        CHECK(bytes.find("3D/3dmodel.model") != std::string::npos && bytes.find("[Content_Types].xml") != std::string::npos, "3mf parts missing");
        CHECK(bytes.compare(bytes.size() - 22, 4, "PK\x05\x06") == 0, "3mf end-of-central-directory missing");

        std::vector<float> uv((size_t)out.V() * 2, 0.5f);
        const std::vector<unsigned char> rgba(8 * 8 * 4, 200);
        const PrintTexture texture{uv.data(), rgba.data(), 8};
        const std::string coloured = (dir / "trellis-test-print-tex.3mf").string();
        CHECK(write_3mf(coloured.c_str(), out.verts.data(), out.V(), out.faces.data(), out.F(), 80.0f, &texture), "write_3mf textured");
        std::ifstream tfile(coloured, std::ios::binary);
        const std::string tbytes((std::istreambuf_iterator<char>(tfile)), std::istreambuf_iterator<char>());
        CHECK(tbytes.find("3D/Textures/base_color.png") != std::string::npos, "3mf texture part missing");
        std::filesystem::remove(plain);
        std::filesystem::remove(coloured);
    }

    {   // Different vertices on one position (decimation leaves a few on dense meshes): the 3MF
        // writer merges by position, which would pinch the solid; separated first, the file holds
        // the same closed mesh, also once a reader merges its printed coordinates.
        PrintOptions options;
        options.res = 48;
        options.faces = 2000;
        const Mesh sound = make_printable(box(0.3f), options);
        for (float size : {10.0f, 100.0f, 400.0f}) {
            Mesh m = sound;
            const auto stack = [&](int32_t to, int32_t from) { for (int k = 0; k < 3; ++k) m.verts[3 * (size_t)to + k] = m.verts[3 * (size_t)from + k]; };
            stack(m.faces[1], m.faces[0]);                       // the ends of one edge
            stack(m.faces[2], m.faces[0]);                       // and the whole triangle
            stack(m.faces[3 * 700], m.faces[3 * 300]);           // two unrelated vertices
            const auto merged = [](Mesh w) { weld_exact(w.verts, w.faces); return audit(w); };
            CHECK(audit(m).watertight() && !merged(m).watertight(), "stacked fixture is sound once welded");
            const std::vector<float> before = m.verts;
            CHECK(separate_coincident_vertices(m.verts) == 3, "stacked vertices not separated");
            float farthest = 0;
            for (size_t i = 0; i < before.size(); ++i) farthest = std::max(farthest, std::fabs(m.verts[i] - before[i]));
            CHECK(farthest < 2e-5f, "moved by %g", farthest);
            CHECK(merged(m).watertight(), "separated: %s", audit_summary(merged(m)).c_str());
            CHECK(separate_coincident_vertices(m.verts) == 0, "separation is not idempotent");

            const std::string path = (std::filesystem::temp_directory_path() / "trellis-test-stacked.3mf").string();
            CHECK(write_3mf(path.c_str(), m.verts.data(), m.V(), m.faces.data(), m.F(), size), "write_3mf stacked");
            std::ifstream file(path, std::ios::binary);
            const std::string model = zip_part(std::string((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>()), "3D/3dmodel.model");
            Mesh read;
            for (size_t at = model.find("<vertex "); at != std::string::npos; at = model.find("<vertex ", at + 1)) {
                float p[3] = {0, 0, 0};
                CHECK(std::sscanf(model.c_str() + at, "<vertex x=\"%f\" y=\"%f\" z=\"%f\"", &p[0], &p[1], &p[2]) == 3, "vertex line");
                read.verts.insert(read.verts.end(), p, p + 3);
            }
            for (size_t at = model.find("<triangle "); at != std::string::npos; at = model.find("<triangle ", at + 1)) {
                int t[3] = {0, 0, 0};
                CHECK(std::sscanf(model.c_str() + at, "<triangle v1=\"%d\" v2=\"%d\" v3=\"%d\"", &t[0], &t[1], &t[2]) == 3, "triangle line");
                read.faces.insert(read.faces.end(), t, t + 3);
            }
            CHECK(read.F() == m.F() && audit(read).watertight() && merged(read).watertight(), "3mf at %g mm: %s", size, audit_summary(merged(read)).c_str());
            file.close();
            std::filesystem::remove(path);
        }
    }

    {   // Repair: a missing face, a zero-thickness fin and an inside-out winding.
        Mesh m = box(0.3f);
        m.faces.resize(m.faces.size() - 3);                                   // open a triangle
        for (int k : {0, 1, 2, 0, 2, 1}) m.faces.push_back(m.faces[(size_t)k]);   // fin: same face twice, opposite
        for (size_t f = 0; f < m.faces.size(); f += 3) std::swap(m.faces[f + 1], m.faces[f + 2]);
        CHECK(!audit(m).watertight(), "broken fixture is watertight");
        CHECK(repair_for_print(m.verts, m.faces) > 0, "repair changed nothing");
        const MeshAudit a = audit(m);
        CHECK(a.watertight() && std::fabs(a.volume - 0.216) < 1e-5, "repaired: %s", audit_summary(a).c_str());
        CHECK(repair_for_print(m.verts, m.faces) == 0, "repair is not idempotent");
    }

    {   // Filament colours: paint codes as Snapmaker Orca 2.4.1 writes them (a cube painted
        // with filaments 1..5 and 20), the palette of a cube with six known face colours, the
        // speck merge, and the 3MF parts.
        const int slots[] = {1, 2, 3, 4, 5, 20, 32};
        const char* codes[] = {"4", "8", "0C", "1C", "2C", "2FC", "EFC"};
        for (int i = 0; i < 7; ++i)
            CHECK(paint_color_code(slots[i]) == codes[i], "paint code of %d: %s, expected %s", slots[i], paint_color_code(slots[i]).c_str(), codes[i]);

        // Split painting (Orca split states): decoded here the way Orca's
        // FacetsAnnotation::set_triangle_from_string + TriangleSelector::deserialize read it.
        for (uint8_t s = 0; s < kMaxPrintColors; ++s) {
            CHECK(paint_tree_code(&s, 0) == paint_color_code(s + 1), "leaf tree of slot %d", s + 1);
            const std::vector<uint8_t> same(16, s);
            CHECK(paint_tree_code(same.data(), 2) == paint_color_code(s + 1), "uniform depth-2 tree of slot %d", s + 1);
        }
        std::mt19937 trng(11);
        for (int depth = 1; depth <= 4; ++depth)
            for (int k : {2, 4, 21, 32})
                for (int trial = 0; trial < 20; ++trial) {
                    const int64_t n = (int64_t)1 << (2 * depth);
                    std::vector<uint8_t> leaves(n);
                    // runs, so that some subtrees collapse and some do not
                    for (int64_t i = 0; i < n; ++i) leaves[i] = (i == 0 || trng() % 4 == 0) ? (uint8_t)(trng() % k) : leaves[i - 1];
                    const std::string code = paint_tree_code(leaves.data(), depth);
                    std::vector<uint8_t> back;
                    CHECK(decode_paint(code, depth, back) && back == leaves, "split tree round trip, depth %d, %d colours: %s",
                          depth, k, code.c_str());
                }

        // A red disc on a blue 100 mm square made of two triangles: both are painted in parts
        // (141 mm diagonal at 1 mm cells -> depth 8), and each decoded leaf, placed with the
        // TriangleSelector's child geometry, has the colour of the texture at its centre.
        {
            Mesh sq;
            sq.verts = {0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0};
            sq.faces = {0, 1, 2, 0, 2, 3};
            const std::vector<float> suv = {0, 0, 1, 0, 1, 1, 0, 1};
            const int T = 256;
            const double cx = 0.5, cy = 0.45, r = 0.3;
            std::vector<unsigned char> img((size_t)T * T * 4, 255);
            for (int y = 0; y < T; ++y)
                for (int x = 0; x < T; ++x) {
                    const double u = (x + 0.5) / T, v = (y + 0.5) / T;
                    const bool in = (u - cx) * (u - cx) + (v - cy) * (v - cy) < r * r;
                    unsigned char* p = &img[4 * ((size_t)y * T + x)];
                    p[0] = in ? 220 : 30; p[1] = 30; p[2] = in ? 30 : 220;
                }
            const PrintTexture disc{suv.data(), img.data(), T};
            ColorOptions dco;
            dco.count = 2; dco.lift = 0.0f; dco.speck_mm2 = 4.0f;
            dco.cell_mm = 0.0f;
            const PrintColors whole = quantize_print_colors(sq.verts.data(), sq.V(), sq.faces.data(), sq.F(), disc, 100.0f, dco);
            CHECK(whole.face_code.empty(), "cell 0 split the triangles");
            dco.cell_mm = 1.0f;
            const PrintColors pc = quantize_print_colors(sq.verts.data(), sq.V(), sq.faces.data(), sq.F(), disc, 100.0f, dco);
            CHECK(pc.palette.size() == 2 && pc.face_code.size() == 2, "disc: %zu slots, %zu codes", pc.palette.size(), pc.face_code.size());
            if (pc.palette.size() == 2 && pc.face_code.size() == 2) {
                const int red = (pc.palette[0] >> 16) > (pc.palette[0] & 0xFF) ? 0 : 1;
                const double area_disc = 3.14159265 * r * r;
                CHECK(std::fabs(pc.share[red] - area_disc) < 0.01, "disc share %g, expected %g", pc.share[red], area_disc);
                int64_t wrong = 0, total = 0;
                for (int f = 0; f < 2; ++f) {
                    std::vector<uint8_t> leaves;
                    const bool ok = decode_paint(pc.face_code[f], 8, leaves);
                    CHECK(ok && pc.face_code[f].size() > 3, "disc face %d: code of %zu digits does not decode", f, pc.face_code[f].size());
                    if (!ok) continue;
                    size_t at = 0;
                    std::function<void(const double*, const double*, const double*, int)> walk =
                        [&](const double* a, const double* b, const double* c, int d) {
                            if (d == 0) {
                                const double u = (a[0] + b[0] + c[0]) / 3, v = (a[1] + b[1] + c[1]) / 3;
                                const double dist = std::sqrt((u - cx) * (u - cx) + (v - cy) * (v - cy));
                                const uint8_t s = leaves[at++];
                                if (std::fabs(dist - r) > 0.02) { ++total; wrong += (s == red) != (dist < r); }
                                return;
                            }
                            const double ab[2] = {(a[0] + b[0]) / 2, (a[1] + b[1]) / 2}, bc[2] = {(b[0] + c[0]) / 2, (b[1] + c[1]) / 2},
                                         ca[2] = {(c[0] + a[0]) / 2, (c[1] + a[1]) / 2};
                            walk(a, ab, ca, d - 1); walk(ab, b, bc, d - 1); walk(bc, c, ca, d - 1); walk(ab, bc, ca, d - 1);
                        };
                    const double UV[8] = {0, 0, 1, 0, 1, 1, 0, 1};
                    const double* P[4] = {&UV[0], &UV[2], &UV[4], &UV[6]};
                    const int32_t* t = &sq.faces[3 * f];
                    walk(P[t[0]], P[t[1]], P[t[2]], 8);
                }
                CHECK(total > 100000 && wrong == 0, "disc: %lld of %lld leaves away from the rim have the wrong colour",
                      (long long)wrong, (long long)total);
                printf("split paint: 2 triangles -> codes of %zu and %zu digits, disc share %.4f (%.4f)\n",
                       pc.face_code[0].size(), pc.face_code[1].size(), pc.share[red], area_disc);
            }
        }
        // T-junction: a tall blue triangle (split to depth 7) on a red sliver below it (depth 6)
        // that shares its base; the two faces have their own UV vertices (a seam). Their leaves
        // share no vertices along the base, yet the 0.3 mm2 sliver must merge into the blue as
        // a speck, which only the border along the base allows.
        {
            Mesh tj;
            tj.verts = {0, 0, 0, 1, 0, 0, 0.5f, 3, 0,      // blue: base + apex
                        0, 0, 0, 1, 0, 0, 0.5f, -0.0005f, 0};   // red sliver under the base
            tj.faces = {0, 1, 2, 3, 5, 4};
            const std::vector<float> tuv = {0.1f, 0.1f, 0.3f, 0.1f, 0.2f, 0.3f, 0.85f, 0.85f, 0.95f, 0.85f, 0.9f, 0.9f};
            const int T = 64;
            std::vector<unsigned char> img((size_t)T * T * 4, 255);
            for (int y = 0; y < T; ++y)
                for (int x = 0; x < T; ++x) {
                    const bool red = x > 0.8 * T && y > 0.8 * T;
                    unsigned char* q = &img[4 * ((size_t)y * T + x)];
                    q[0] = red ? 220 : 30; q[1] = 30; q[2] = red ? 30 : 220;
                }
            const PrintTexture ttex{tuv.data(), img.data(), T};
            ColorOptions tco;
            tco.count = 2; tco.lift = 0.0f; tco.speck_mm2 = 4.0f; tco.cell_mm = 1.0f;
            const PrintColors kept = [&] { ColorOptions o = tco; o.speck_mm2 = 0; return quantize_print_colors(
                tj.verts.data(), tj.V(), tj.faces.data(), tj.F(), ttex, 100.0f, o); }();
            CHECK(kept.palette.size() == 2 && kept.face_code.size() == 2, "T-junction fixture: %zu slots without the merge",
                  kept.palette.size());
            const PrintColors merged = quantize_print_colors(tj.verts.data(), tj.V(), tj.faces.data(), tj.F(), ttex, 100.0f, tco);
            CHECK(merged.palette.size() == 1 && merged.patches == 1, "T-junction speck not merged: %zu slots, %d patches",
                  merged.palette.size(), merged.patches);
        }

        Mesh cube;
        std::vector<float> uv;
        std::vector<unsigned char> rgba;
        coloured_cube(cube, uv, rgba);
        const PrintTexture tex{uv.data(), rgba.data(), 48};
        ColorOptions co;
        co.lift = 0.0f;   // exact colours
        for (int k : {6, 8}) {
            co.count = k;
            const PrintColors pc = quantize_print_colors(cube.verts.data(), cube.V(), cube.faces.data(), cube.F(), tex, 100.0f, co);
            CHECK(pc.palette.size() == 6 && pc.patches == 6, "cube, %d colours asked: %zu slots, %d patches", k, pc.palette.size(), pc.patches);
            bool exact = pc.face_slot.size() == 12;
            for (int q = 0; q < 6 && exact; ++q) {
                const int s = pc.face_slot[2 * q];
                exact = pc.face_slot[2 * q + 1] == s && std::fabs(pc.share[s] - 1 / 6.0) < 1e-6;
                for (int c = 0; c < 3; ++c)
                    exact = exact && std::abs((int)(pc.palette[s] >> (16 - 8 * c) & 0xFF) - (int)kFaceColours[q][c]) <= 1;
                for (int r = 0; r < q; ++r) exact = exact && pc.face_slot[2 * r] != s;
            }
            CHECK(exact, "cube, %d colours asked: faces do not get their own colour", k);
        }
        co.count = 3;
        const PrintColors three = quantize_print_colors(cube.verts.data(), cube.V(), cube.faces.data(), cube.F(), tex, 100.0f, co);
        CHECK(three.palette.size() == 3, "cube, 3 colours: %zu slots", three.palette.size());

        // A 25 mm2 speck of blue in red: kept at speck 0 and at 20 mm2, merged at 30 mm2. Two
        // adjacent specks (blue, green) under the limit both turn red instead of trading colours.
        Mesh sheet; std::vector<float> suv; std::vector<unsigned char> srgba;
        speck_sheet(sheet, suv, srgba, {{5, 5, 1}});
        const PrintTexture stex{suv.data(), srgba.data(), 4};
        co.count = 2;
        for (float speck : {0.0f, 20.0f, 30.0f}) {
            co.speck_mm2 = speck;
            const PrintColors pc = quantize_print_colors(sheet.verts.data(), sheet.V(), sheet.faces.data(), sheet.F(), stex, 100.0f, co);
            const size_t expect = speck > 25 ? 1 : 2;
            CHECK(pc.palette.size() == expect && pc.patches == (int)expect, "speck %g: %zu slots, %d patches", speck, pc.palette.size(), pc.patches);
        }
        Mesh pair; std::vector<float> puv; std::vector<unsigned char> prgba;
        speck_sheet(pair, puv, prgba, {{5, 5, 1}, {6, 5, 2}});
        const PrintTexture ptex{puv.data(), prgba.data(), 4};
        co.count = 3;
        co.speck_mm2 = 30.0f;   // each speck 25 mm2, together 50
        const PrintColors pc2 = quantize_print_colors(pair.verts.data(), pair.V(), pair.faces.data(), pair.F(), ptex, 100.0f, co);
        CHECK(pc2.palette.size() == 1 && pc2.palette[0] == 0xDC1E1Eu, "two adjacent specks: %zu slots, first #%06X", pc2.palette.size(),
              pc2.palette.empty() ? 0u : pc2.palette[0]);

        // The package: paint codes per triangle, the standard colours, the filament list.
        co.count = 6; co.speck_mm2 = 4.0f;
        const PrintColors pc = quantize_print_colors(cube.verts.data(), cube.V(), cube.faces.data(), cube.F(), tex, 100.0f, co);
        const std::string path = (std::filesystem::temp_directory_path() / "trellis-test-print-colors.3mf").string();
        CHECK(write_3mf(path.c_str(), cube.verts.data(), cube.V(), cube.faces.data(), cube.F(), 100.0f, &tex, &pc), "write_3mf colours");
        std::ifstream file(path, std::ios::binary);
        const std::string zip((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        const std::string model = zip_part(zip, "3D/3dmodel.model"), settings = zip_part(zip, "Metadata/project_settings.config");
        CHECK(count_of(model, "paint_color=") == 12 && count_of(model, "<base ") == 6 && count_of(model, "pid=\"1\" p1=") == 12,
              "colour 3MF model: %zu paint, %zu base", count_of(model, "paint_color="), count_of(model, "<base "));
        for (int s = 1; s <= 6; ++s)
            CHECK(count_of(model, "paint_color=\"" + paint_color_code(s) + "\"") == 2, "slot %d is not on exactly two triangles", s);
        CHECK(model.find("texture2d") == std::string::npos && zip_part(zip, "3D/Textures/base_color.png").empty(), "colour 3MF still has the texture");
        char hex[16];
        std::snprintf(hex, sizeof hex, "\"#%06X\"", (unsigned)pc.palette[0]);
        CHECK(settings.find("\"filament_colour\"") != std::string::npos && settings.find(hex) != std::string::npos,
              "filament list missing or without %s: %s", hex, settings.c_str());
        if (!g_fail) std::filesystem::remove(path);
    }

    CHECK(wall_cells_for(0, 100, 512, 1) == 0 && std::fabs(wall_cells_for(0.8f, 100, 512, 1) - 4.096f) < 1e-3f, "wall_cells_for");

    {   // Thin walls: a sheet with no thickness comes out 2 cells thick; asked for 6 it is
        // grown to about that, while a thick box next to the same option does not change.
        const Mesh sheet = flat_sheet(false);
        RemeshOptions wall = solid;
        wall.min_wall_cells = 6.0f;
        const MeshAudit thin = audit(remesh(sheet, res, solid)), grown = audit(remesh(sheet, res, wall));
        const float t0 = (thin.bbox_max[2] - thin.bbox_min[2]) / cell, t1 = (grown.bbox_max[2] - grown.bbox_min[2]) / cell;
        CHECK(thin.watertight() && t0 > 1.5f && t0 < 3.0f, "plain sheet is %g cells thick", t0);
        CHECK(grown.watertight() && grown.components == 1 && t1 > 5.0f && t1 < 9.0f, "grown sheet is %g cells thick: %s", t1, audit_summary(grown).c_str());
        const double plain_box = audit(remesh(box(0.3f), res, solid)).volume, walled_box = audit(remesh(box(0.3f), res, wall)).volume;
        CHECK(std::fabs(walled_box - plain_box) < 0.01 * plain_box, "a thick box changed under min_wall_cells: %g vs %g", walled_box, plain_box);
    }

    {   // Report and stance. A big block on a small off-centre foot falls over; the automatic
        // base cannot fix that by cutting, so it adds a pedestal, and then the model stands.
        Mesh lean;
        add_box(lean, std::array<float, 3>{-0.30f, -0.05f, -0.30f}.data(), std::array<float, 3>{-0.20f, 0.05f, -0.10f}.data());
        add_box(lean, std::array<float, 3>{-0.30f, -0.15f, -0.10f}.data(), std::array<float, 3>{0.30f, 0.15f, 0.20f}.data());
        RemeshOptions flat = solid;
        set_print_base(flat, lean.verts.data(), lean.V(), 2, 0.02f);
        const Mesh a = remesh(lean, res, flat);
        const PrintReport falls = print_report(a.verts.data(), a.V(), a.faces.data(), a.F(), 100.0f);
        CHECK(falls.audit.watertight() && falls.flat_base && !falls.stands && !falls.ok(), "leaning block: %s", print_report_text(falls).c_str());
        RemeshOptions stable = solid;
        set_print_base(stable, lean.verts.data(), lean.V(), 2, -1.0f);
        const Mesh b = remesh(lean, res, stable);
        const PrintReport stands = print_report(b.verts.data(), b.V(), b.faces.data(), b.F(), 100.0f);
        CHECK(stands.audit.watertight() && stands.audit.components == 1 && stands.flat_base && stands.stands && stands.tip_angle_deg > 10.0f,
              "pedestal: %s", print_report_text(stands).c_str());
        CHECK(std::fabs(stands.size_mm[2] - 100.0f) < 30.0f && stands.volume_cm3 > 0, "report size %g mm, volume %g", stands.size_mm[2], stands.volume_cm3);

        // A plain box on its cut base: stands, thick walls, no warnings; the JSON says so.
        RemeshOptions cut = solid;
        set_print_base(cut, box(0.3f).verts.data(), 8, 2, 0.05f);
        const Mesh c = remesh(box(0.3f), res, cut);
        const PrintReport fine = print_report(c.verts.data(), c.V(), c.faces.data(), c.F(), 100.0f);
        CHECK(fine.ok() && fine.stands && fine.tip_angle_deg > 30.0f && fine.thin_area_pct < 0.5, "box report: %s", print_report_text(fine).c_str());
        CHECK(print_report_json(fine).find("\"ok\":true") != std::string::npos, "report json: %s", print_report_json(fine).c_str());
        // The 2-cell sheet at 100 mm is about 3 mm thick here; ask for 10 mm and it is all thin.
        const Mesh d = remesh(flat_sheet(true), res, cut);
        const PrintReport thin_report = print_report(d.verts.data(), d.V(), d.faces.data(), d.F(), 100.0f, 2, 10.0f);
        CHECK(thin_report.thin_area_pct > 50.0 && !thin_report.ok(), "thin sheet report: %s", print_report_text(thin_report).c_str());
    }

    if (argc > 1) {
        Mesh m;
        std::string error;
        MeshNorm norm;
        CHECK(load_mesh(argv[1], m, error) && normalize_mesh_trellis(m, norm), "load %s: %s", argv[1], error.c_str());
        PrintOptions options;
        options.res = 256;
        options.faces = 50000;
        options.base = 0.02f;
        const MeshAudit a = audit(make_printable(m, options));
        printf("%s -> %s\n", argv[1], audit_summary(a).c_str());
        CHECK(a.watertight(), "%s is not watertight after make_printable", argv[1]);
    }

    if (g_fail) { fprintf(stderr, "%d check(s) failed\n", g_fail); return 1; }
    printf("mesh_print: all checks passed\n");
    return 0;
}

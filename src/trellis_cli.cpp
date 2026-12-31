// trellis-cli: image -> 3D mesh (.glb), the TRELLIS.2 geometry pipeline in GGML.
//   trellis-cli <image.png> <out.glb> [gpu] [models_dir] [seed]
// Models are loaded/freed per stage to keep VRAM modest.
#include "trellis_model.h"
#include "trellis_debug.h"
#include "trellis_sched.h"
#include "preprocess.h"
#include "birefnet.h"   // BirefnetAllocError: the GPU->CPU->threshold fallback keys on it
#include "dinov3.h"
#include "pixal3d.h"
#include "pixal3d_views.h"
#include "flow_runner.h"
#include "multiview.h"
#include "mv_pose.h"
#include "mesh_io.h"
#include "mesh_voxelize.h"
#include "shape_encoder.h"
#include "direct3d_geom.h"
#include "direct3d_dit.h"
#include "gguf.h"   // flow_model_resolution: read a flow's config without loading its weights
#include "ss_decoder.h"
#include "shape_decoder.h"
#include "dual_grid.h"
#include "mesh_glb.h"
#include "uv_bake.h"
#include "tri_bvh.h"
#include "remesh_dc.h"
#include "mesh_print.h"
#include "mesh_shape.h"
#include "stb_image_write.h"
#include "trellis_run.h"
#include "retopo_process.h"
#include "ggml.h"   // proj_in_channels is read straight off the checkpoint's proj_linear weight
#include "ggml-cpu.h"   // ggml_backend_is_cpu: the BiRefNet retry only makes sense off the CPU

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <random>
#include <vector>
#include <string>
#include <chrono>
#include <set>
#include <array>
#include <cmath>
#include <stdexcept>
#include <cctype>
#include <filesystem>
#include <system_error>
#ifdef __linux__
#include <sys/wait.h>
#include <spawn.h>
#include <unistd.h>
#endif

using std::vector;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static bool backend_is_htp(const std::string& backend) {
    if (backend.size() != 3) return false;
    return std::tolower((unsigned char)backend[0]) == 'h' &&
           std::tolower((unsigned char)backend[1]) == 't' &&
           std::tolower((unsigned char)backend[2]) == 'p';
}
// Longest bounding-box side of a vertex array: what --print-size maps to millimetres.
static float print_extent(const vector<float>& v) {
    float lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {-1e30f, -1e30f, -1e30f};
    for (size_t i = 0; i + 2 < v.size(); i += 3)
        for (int k = 0; k < 3; ++k) { lo[k] = std::min(lo[k], v[i + k]); hi[k] = std::max(hi[k], v[i + k]); }
    const float e = std::max(hi[0] - lo[0], std::max(hi[1] - lo[1], hi[2] - lo[2]));
    return e > 0 ? e : 1.0f;
}
// Printability report for the final geometry: always logged, also JSON with --print-report.
static trellis::PrintReport make_print_report(const trellis::TrellisParams& cfg, const vector<float>& v, const vector<int32_t>& f, int up_axis) {
    return trellis::print_report(v.data(), (int64_t)v.size() / 3, f.data(), (int64_t)f.size() / 3,
                                 cfg.print_size, up_axis, cfg.print_wall);
}
static bool emit_print_report(const trellis::TrellisParams& cfg, const trellis::PrintReport& report) {
    fputs(trellis::print_report_text(report).c_str(), stdout);
    if (cfg.print_report.empty()) return true;
    FILE* out = fopen(cfg.print_report.c_str(), "wb");
    const std::string json = trellis::print_report_json(report);
    const bool ok = out && fwrite(json.data(), 1, json.size(), out) == json.size();
    if (out) fclose(out);
    if (!ok) fprintf(stderr, "[trellis] cannot write %s\n", cfg.print_report.c_str());
    return ok;
}
// [dbg] overall stats of a flat tensor — used to compare LR vs HR shape-SLAT in decode space.
// Pixal3D's projection grid is y-up with the camera on +z (pixal3d_project_cell: image up =
// grid y). TRELLIS.2's is z-up with the front on -y, which is what the writers' (x,y,z)->(x,z,-y)
// glTF rotation assumes. Without this, Pixal3D models are written lying on their backs. The
// rotation is applied only to the final vertex arrays, after every stage that samples the voxel
// grid (remesh, PBR bake) has run in grid coordinates. det = +1, so winding is unchanged.
static void pixal3d_to_trellis_frame(vector<float>& v) {
    for (size_t i = 0; i + 2 < v.size(); i += 3) {
        const float y = v[i + 1], z = v[i + 2];
        v[i + 1] = -z;
        v[i + 2] = y;
    }
}

static void slat_stats(const char* tag, const vector<float>& v) {
    if (v.empty()) { printf("      [stats] %s EMPTY\n", tag); return; }
    double s = 0, s2 = 0; float mn = 0, mx = 0; bool first = true; size_t bad = 0;
    for (float x : v) {
        if (std::isnan(x) || std::isinf(x)) { bad++; continue; }
        s += x; s2 += (double)x * x;
        if (first) { mn = mx = x; first = false; } else { if (x < mn) mn = x; if (x > mx) mx = x; }
    }
    size_t n = v.size() - bad; double mean = n ? s / n : 0, var = n ? s2 / n - mean * mean : 0;
    printf("      [stats] %s n=%zu mean=%.4f std=%.4f min=%.3f max=%.3f nan/inf=%zu\n",
           tag, v.size(), mean, var > 0 ? std::sqrt(var) : 0.0, mn, mx, bad);
}

static const float SHAPE_MEAN[32]={0.781296f,0.018091f,-0.495192f,-0.558457f,1.060530f,0.093252f,1.518149f,-0.933218f,-0.732996f,2.604095f,-0.118341f,-2.143904f,0.495076f,-2.179512f,-2.130751f,-0.996944f,0.261421f,-2.217463f,1.260067f,-0.150213f,3.790713f,1.481266f,-1.046058f,-1.523667f,-0.059621f,2.220780f,1.621212f,0.877230f,0.567247f,-3.175944f,-3.186688f,1.578665f};
static const float SHAPE_STD[32]={5.972266f,4.706852f,5.445010f,5.209927f,5.320220f,4.547237f,5.020802f,5.444004f,5.226681f,5.683095f,4.831436f,5.286469f,5.652043f,5.367606f,5.525084f,4.730578f,4.805265f,5.124013f,5.530808f,5.619001f,5.103930f,5.417670f,5.269677f,5.547194f,5.634698f,5.235274f,6.110351f,5.511298f,6.237273f,4.879207f,5.347008f,5.405691f};
static const float TEX_MEAN[32]={3.501659f,2.212398f,2.226094f,0.251093f,-0.026248f,-0.687364f,0.439898f,-0.928075f,0.029398f,-0.339596f,-0.869527f,1.038479f,-0.972385f,0.126042f,-1.129303f,0.455149f,-1.209521f,2.069067f,0.544735f,2.569128f,-0.323407f,2.293000f,-1.925608f,-1.217717f,1.213905f,0.971588f,-0.023631f,0.106750f,2.021786f,0.250524f,-0.662387f,-0.768862f};
static const float TEX_STD[32]={2.665652f,2.743913f,2.765121f,2.595319f,3.037293f,2.291316f,2.144656f,2.911822f,2.969419f,2.501689f,2.154811f,3.163343f,2.621215f,2.381943f,3.186697f,3.021588f,2.295916f,3.234985f,3.233086f,2.260140f,2.874801f,2.810596f,3.292720f,2.674999f,2.680878f,2.372054f,2.451546f,2.353556f,2.995195f,2.379849f,2.786195f,2.775190f};

// Shared background-removal helper for the single-image Direct3D-V3 pipeline,
// mirroring the GPU -> CPU -> threshold fallback of the main multi-view loop.
static std::vector<unsigned char> make_cutout(const std::string& img, const std::string& M,
                                              int gpu, int birefnet_mode, bool bg_on_cpu, int& cut_sz) {
    bool birefnet = birefnet_mode == 1;
    if (birefnet_mode < 0) {
        if (trellis::image_has_alpha(img)) {
            birefnet = false;
        } else {
            FILE* bf = fopen((M + "/birefnet.gguf").c_str(), "rb");
            if (bf) { fclose(bf); birefnet = true; }
            else printf("      (birefnet.gguf not found -- falling back to threshold matte)\n");
        }
    }
    if (!birefnet) return trellis::threshold_cutout(img, cut_sz);

    trellis::Model bm;
    bool bm_cpu = false;
    struct BmGuard { trellis::Model& m; ~BmGuard() { m.free(); } } guard{bm};
    auto load_bm = [&](bool on_cpu) {
        bm.free();
        const std::string saved = trellis::g_backend;
        if (on_cpu) trellis::g_backend = "CPU";
        try { bm = trellis::Model::load(M + "/birefnet.gguf", on_cpu ? -1 : gpu); }
        catch (...) { trellis::g_backend = saved; throw; }
        trellis::g_backend = saved;
        bm_cpu = ggml_backend_is_cpu(bm.backend);
    };
    std::vector<unsigned char> cutout;
    try {
        load_bm(bg_on_cpu);
        cutout = trellis::birefnet_cutout(img, bm, gpu < 0 ? 0 : gpu, cut_sz);
    } catch (const trellis::BirefnetAllocError& e) {
        printf("      %s\n", e.what());
        if (!bm_cpu) {
            printf("      -> retrying BiRefNet on the CPU backend (same matte, slower)\n"); fflush(stdout);
            try { load_bm(true); cutout = trellis::birefnet_cutout(img, bm, gpu < 0 ? 0 : gpu, cut_sz); }
            catch (const std::exception& e2) { printf("      %s\n", e2.what()); }
        }
        if (cutout.empty()) {
            if (birefnet_mode == 1) throw;
            printf("      -> falling back to the threshold matte; bright highlights may punch holes\n"); fflush(stdout);
            cutout = trellis::threshold_cutout(img, cut_sz);
        }
    }
    return cutout;
}

// How a caller-supplied mesh (--refine-mesh, --texture-mesh) goes back to its file's frame.
struct InputFrame {
    const trellis::MeshNorm* restore = nullptr;   // position and scale; nullptr = stay in the grid frame
    trellis::AxisMap orient_undo;                 // undoes --mesh-up / --mesh-yaw (with restore)
    bool  keep_triangles = false;                 // --texture-mesh: paint the triangles as they are
    float keep_size_mm = 0;                       // --texture-mesh: the file's longest side, for the 3MF
};

// Shared postprocess + export for all pipelines (TRELLIS.2, Pixal3D, Direct3D-V3, --texture-mesh):
// --dump-post, --retopo (trellis-retopo-atlas), or narrow-band DC remesh (a closed solid with
// --watertight) -> QEM decimation -> optional normal map -> xatlas/box-UV PBR bake -> GLB, 3MF, PLY.
static int export_textured_mesh(trellis::Mesh& mesh,
                                int geom_res,
                                const std::vector<std::array<int,3>>& pbr_coords,
                                const std::vector<float>& pbr6,
                                int pbr_res,
                                const std::vector<std::array<int,3>>* dual_pbr_coords,
                                const std::vector<float>* dual_pbr6,
                                int dual_pbr_res,
                                const char* dual_pbr_path,
                                std::vector<float>& colors,
                                const trellis::TrellisParams& cfg,
                                bool pix,
                                const InputFrame& frame,
                                const std::filesystem::path& retopo_driver,
                                const std::filesystem::path& retopo_run,
                                uint32_t run_seed,
                                double t0,
                                bool allow_untextured_fallback) {
    namespace fs = std::filesystem;
    const std::string& outglb = cfg.output;
    const bool cascade = cfg.cascade;
    const bool texmesh = frame.keep_triangles;

    if (!cfg.dump_post.empty()) {
        // Machine-readable output for external post-processing pipelines
        // (simplification budgets / UV / baking done by the caller, e.g.
        // QtMeshEditor): the CLEANED geometry mesh + the sparse PBR volume it
        // would be baked from, then exit before decimate/UV/bake/GLB.
        //
        // The reference cleanup chain runs first (same as the GLB path):
        // weld -> fill_small_holes -> narrow-band DC remesh -> clean ->
        // drop floaters. The raw dual-grid decode is non-manifold at
        // sub-voxel scale with inconsistently-wound patches — downstream
        // consumers hit unwrap/simplify/culling pathologies on it — while
        // the remeshed shell is watertight with consistent winding. Falls
        // back to the raw decoded mesh if the remesh produces nothing.
        //
        // Binary layout matches the TRELLIS_DUMP_POST debug env:
        // i32 V,F,Mv,res; f32 verts[V*3]; i32 faces[F*3]; i32 coords[Mv*3];
        // f32 pbr6[Mv*6] (base_color.rgb, metallic, roughness, alpha in [0,1]).
        trellis::weld_vertices(mesh.verts, mesh.faces, nullptr,
                               1.0f / ((float)geom_res * 8.0f));
        trellis::fill_small_holes(mesh.faces);
        trellis::TriBvh dbvh = trellis::TriBvh::build(mesh.verts.data(), mesh.V(),
                                                      mesh.faces.data(), mesh.F());
        const int dband = cfg.band > 0 ? cfg.band : std::max(1, geom_res / 512);
        trellis::Mesh rm = trellis::remesh_narrow_band_dc(mesh.verts.data(), mesh.V(),
                                                          mesh.faces.data(), mesh.F(),
                                                          dbvh, geom_res, dband);
        if (rm.F() > 0) {
            trellis::clean_mesh(rm.V(), rm.faces);
            trellis::drop_small_components(rm.verts, rm.faces, 0.02f);
        }
        const std::vector<float>&   dverts = rm.F() > 0 ? rm.verts : mesh.verts;
        const std::vector<int32_t>& dfaces = rm.F() > 0 ? rm.faces : mesh.faces;
        FILE* dfp = fopen(cfg.dump_post.c_str(), "wb");
        if (!dfp) { fprintf(stderr, "cannot write %s\n", cfg.dump_post.c_str()); return 1; }
        const int dV = (int)dverts.size() / 3, dFc = (int)dfaces.size() / 3;
        const int Mv = pbr6.empty() ? 0 : (int)pbr_coords.size(), res = pbr_res;
        fwrite(&dV,4,1,dfp); fwrite(&dFc,4,1,dfp); fwrite(&Mv,4,1,dfp); fwrite(&res,4,1,dfp);
        fwrite(dverts.data(),4,(size_t)dV*3,dfp);
        fwrite(dfaces.data(),4,(size_t)dFc*3,dfp);
        if (Mv) {
            for (auto& c : pbr_coords) { int xyz[3] = {c[0],c[1],c[2]}; fwrite(xyz,4,3,dfp); }
            fwrite(pbr6.data(),4,(size_t)Mv*6,dfp);
        }
        fclose(dfp);
        printf("[7/7] cleaned dump -> %s (V=%d F=%d%s, PBR=%d @res%d)\n",
               cfg.dump_post.c_str(), dV, dFc,
               rm.F() > 0 ? " remeshed" : " raw (remesh empty)", Mv, res);
        printf("done in %.1fs -> %s\n", now() - t0, cfg.dump_post.c_str());
        return 0;
    }

    const int print_up_axis = pix ? 1 : 2;   // Pixal3D grids are y-up until the final rotation
    printf("[7/7] write %s\n", outglb.c_str());
    bool textured = false;
    if (!pbr6.empty()) {   // UV-baked textured GLB (PBR material)
        // UV method: xatlas unwrap by default — unique chart space per face, no projection
        // overlap. --box-uv selects the voxel-native 6-way box projection: O(F) and seconds vs
        // xatlas's ~superlinear chart-compute (grid 384 -> 382K faces took >9min pre-decimation),
        // occlusion-aware bucket assignment + depth-tested raster keep its bleed low.
        const bool boxuv = !cfg.xatlas;
        // --texture-mesh: the 3MF keeps the file's size unless --print-size was given.
        const float print_size = texmesh && !cfg.print_size_set ? frame.keep_size_mm : cfg.print_size;
        const int T = cfg.tex >= 0 ? cfg.tex : (cascade ? 2048 : 1024);
        auto dump_post = [&](const char* path) {
            FILE* dfp = fopen(path,"wb");
            if (!dfp) return false;
            const int dV=mesh.V(), dFc=mesh.F(), Mv=(int)pbr_coords.size(), res=pbr_res;
            bool ok=fwrite(&dV,4,1,dfp)==1 && fwrite(&dFc,4,1,dfp)==1 &&
                    fwrite(&Mv,4,1,dfp)==1 && fwrite(&res,4,1,dfp)==1 &&
                    fwrite(mesh.verts.data(),4,(size_t)dV*3,dfp)==(size_t)dV*3 &&
                    fwrite(mesh.faces.data(),4,(size_t)dFc*3,dfp)==(size_t)dFc*3;
            for (const auto& c : pbr_coords) {
                int xyz[3]={c[0],c[1],c[2]};
                ok=fwrite(xyz,4,3,dfp)==3 && ok;
            }
            ok=fwrite(pbr6.data(),4,(size_t)Mv*6,dfp)==(size_t)Mv*6 && ok;
            ok=fclose(dfp)==0 && ok;
            return ok;
        };
        if (const char* dp=std::getenv("TRELLIS_DUMP_POST")) {
            if (!dump_post(dp)) {
                fprintf(stderr,"[trellis] failed writing POST dump %s\n",dp);
                return 1;
            }
            printf("      [dump] post-stage inputs -> %s\n",dp);
        }
        fs::path retopo_post;
        if (cfg.retopo) {
#if defined(__linux__) || defined(_WIN32)
            retopo_post=retopo_run/"source.post";
            if (!dump_post(retopo_post.string().c_str())) {
                fprintf(stderr,"[trellis] failed writing retopo POST %s\n",retopo_post.string().c_str());
                return 1;
            }
            printf("      [retopo] POST and intermediates -> %s\n",retopo_run.string().c_str());
#endif
        }
        if (dual_pbr_path && *dual_pbr_path && dual_pbr_coords && dual_pbr6 && !dual_pbr6->empty()) {
            FILE* dfp = fopen(dual_pbr_path, "wb");
            if (!dfp) {
                fprintf(stderr, "[trellis] cannot open dual PBR dump %s\n", dual_pbr_path);
                return 1;
            }
            int dV = mesh.V(), dFc = mesh.F(), Mv = (int)dual_pbr_coords->size(), res = dual_pbr_res;
            bool ok = fwrite(&dV,4,1,dfp)==1 && fwrite(&dFc,4,1,dfp)==1 &&
                      fwrite(&Mv,4,1,dfp)==1 && fwrite(&res,4,1,dfp)==1 &&
                      fwrite(mesh.verts.data(),4,(size_t)dV*3,dfp)==(size_t)dV*3 &&
                      fwrite(mesh.faces.data(),4,(size_t)dFc*3,dfp)==(size_t)dFc*3;
            for (const auto& c : *dual_pbr_coords) {
                int xyz[3] = {c[0],c[1],c[2]};
                ok = fwrite(xyz,4,3,dfp)==3 && ok;
            }
            ok = fwrite(dual_pbr6->data(),4,dual_pbr6->size(),dfp)==dual_pbr6->size() && ok;
            ok = fclose(dfp)==0 && ok;
            if (!ok) {
                fprintf(stderr, "[trellis] failed writing dual PBR dump %s\n", dual_pbr_path);
                return 1;
            }
            printf("      [dump] secondary PBR on the same geometry -> %s\n", dual_pbr_path);
        }
        if (std::getenv("TRELLIS_STOP_AFTER_POST_DUMP")) return 0;
        if (cfg.retopo) {
#if defined(__linux__) || defined(_WIN32)
            const fs::path quad_glb=retopo_run/"model.glb";
            std::vector<std::string> args={retopo_driver.string(),"--from-post",retopo_post.string(),
                quad_glb.string(),std::to_string(cfg.retopo_grid),
                std::to_string(cfg.retopo_first_faces),std::to_string(cfg.retopo_final_faces),
                std::to_string(cfg.retopo_atlas)};
            if (cfg.retopo_no_weld_fill) args.emplace_back("--no-weld-fill");
#ifdef _WIN32
            std::vector<std::pair<std::wstring,std::wstring>> child_env={
                {L"TEMP",retopo_run.wstring()},{L"TMP",retopo_run.wstring()},
                {L"TRELLIS_RETOPO_SEED",std::to_wstring(run_seed)},
                {L"TRELLIS_RETOPO_COPYRIGHT",trellis::retopo_process::wide(cfg.copyright)},
                {L"TRELLIS_RETOPO_PBR_POST",L""}};
            if (cfg.retopo_dual_pbr && dual_pbr_path)
                child_env.emplace_back(L"TRELLIS_RETOPO_PBR_POST",
                    trellis::retopo_process::wide(dual_pbr_path));
            int status=1;
            try {
                status=trellis::retopo_process::run(retopo_driver,
                    {args.begin()+1,args.end()},child_env);
            } catch (const std::exception& error) {
                fprintf(stderr,"[trellis] cannot launch retopo driver: %s\n",error.what());
                return 1;
            }
            const bool stage_ok=status==0;
#else
            std::vector<char*> raw;
            for (auto& arg:args) raw.push_back(arg.data());
            raw.push_back(nullptr);
            extern char **environ;
            std::vector<std::string> child_env;
            for (char** entry=environ;*entry;++entry) {
                const std::string value(*entry);
                if (value.rfind("TMPDIR=",0)!=0 &&
                    value.rfind("TRELLIS_RETOPO_SEED=",0)!=0 &&
                    value.rfind("TRELLIS_RETOPO_COPYRIGHT=",0)!=0 &&
                    value.rfind("TRELLIS_RETOPO_PBR_POST=",0)!=0)
                    child_env.push_back(value);
            }
            child_env.push_back("TMPDIR="+retopo_run.string());
            child_env.push_back("TRELLIS_RETOPO_SEED="+std::to_string(run_seed));
            child_env.push_back("TRELLIS_RETOPO_COPYRIGHT="+cfg.copyright);
            if (cfg.retopo_dual_pbr && dual_pbr_path) child_env.push_back(std::string("TRELLIS_RETOPO_PBR_POST=")+dual_pbr_path);
            std::vector<char*> env_raw;
            for (auto& value:child_env) env_raw.push_back(value.data());
            env_raw.push_back(nullptr);
            pid_t child=0;
            const int launch=posix_spawn(&child,retopo_driver.c_str(),nullptr,nullptr,
                                         raw.data(),env_raw.data());
            if (launch!=0) {
                fprintf(stderr,"[trellis] cannot launch retopo driver: %d\n",launch);
                return 1;
            }
            int status=0;
            const bool stage_ok=waitpid(child,&status,0)>=0 && WIFEXITED(status) &&
                                WEXITSTATUS(status)==0;
#endif
            if (!stage_ok ||
                !fs::is_regular_file(quad_glb) ||
                !fs::is_regular_file(retopo_run/"model.retopo-accepted.json")) {
                fprintf(stderr,"[trellis] retopo failed; diagnostics in %s\n",retopo_run.string().c_str());
                return 1;
            }
            std::error_code ec;
            fs::path destination=fs::absolute(outglb);
            fs::create_directories(destination.parent_path(),ec);
            if (ec) {
                fprintf(stderr,"[trellis] cannot create output directory: %s\n",ec.message().c_str());
                return 1;
            }
#ifdef _WIN32
            const fs::path staged=destination.string()+".retopo-staged-"+
                                  std::to_string(GetCurrentProcessId());
#else
            const fs::path staged=destination.string()+".retopo-staged-"+std::to_string(getpid());
#endif
            fs::copy_file(quad_glb,staged,fs::copy_options::overwrite_existing,ec);
            if (ec) {
                fprintf(stderr,"[trellis] cannot stage retopo GLB: %s\n",ec.message().c_str());
                fs::remove(staged);
                return 1;
            }
#ifdef _WIN32
            if (!MoveFileExW(staged.c_str(),destination.c_str(),
                             MOVEFILE_REPLACE_EXISTING|MOVEFILE_WRITE_THROUGH))
                ec=std::error_code(GetLastError(),std::system_category());
#else
            fs::rename(staged,destination,ec);
#endif
            if (ec) {
                fprintf(stderr,"[trellis] cannot publish retopo GLB: %s\n",ec.message().c_str());
                fs::remove(staged);
                return 1;
            }
            printf("done in %.1fs -> %s (quad audit: %s)\n",now()-t0,
                   outglb.c_str(),(retopo_run/"model.retopo-accepted.json").string().c_str());
            return 0;
#endif
        }
        trellis::TriBvh bvh;
        trellis::Mesh rm;
        bool solid = false;
        trellis::PrintReport solid_report;
        bool report_pending = false;
        std::vector<float> dv, dp; std::vector<int32_t> df;
        if (texmesh) {
            // The input triangles as they are: no weld, hole fill, remesh or decimation. The
            // surface IS the true one, so the bake needs no snap (no BVH).
            dv = mesh.verts; df = mesh.faces;
        } else {
        trellis::weld_vertices(mesh.verts, mesh.faces, colors.empty() ? nullptr : &colors,
                               1.0f / ((float)geom_res * 8.0f));
        trellis::fill_small_holes(mesh.faces);
        // Reference production pipeline: rebuild the noisy dual-grid mesh as
        // the narrow-band offset shell (watertight manifold), then quadric
        // simplify to the face target. The BVH over the original hole-filled
        // mesh serves both the remesh UDF and the bake's texel snap.
        bvh = trellis::TriBvh::build(mesh.verts.data(), mesh.V(),
                                     mesh.faces.data(), mesh.F());
        // The narrow-band remesh offset is eps = band*scale/res, i.e. it shrinks with
        // resolution. At res-512 (band=1) that offset absorbs the decoder's sub-voxel
        // "outer-skin" noise; at res-1024 the SAME band=1 halves the world-space offset,
        // so the noise survives as the issue-#22 speckle. Default band (cfg.band==0)
        // scales with resolution to keep the offset resolution-independent (512->1,
        // 1024->2, 1536->3); an explicit --band / per-request band forces that value.
        int remesh_band = cfg.band > 0 ? cfg.band : std::max(1, geom_res / 512);
        // --watertight (docs/spec/32-print-ready.md): the same narrow band, but contoured as
        // a signed field -- exterior flood fill, so the inner shell and every cavity are
        // solid -- and extracted as a closed 2-manifold.
        trellis::RemeshOptions remesh_options;
        if (cfg.watertight) {
            remesh_options.solid = true;
            trellis::PrintInterior interior = trellis::PrintInterior::Auto;
            trellis::parse_print_interior(cfg.print_interior.c_str(), interior);
            trellis::set_print_interior(remesh_options, interior, geom_res);
            trellis::set_print_walls(remesh_options, trellis::wall_cells_for(cfg.print_wall, cfg.print_size, geom_res, print_extent(mesh.verts)));
            trellis::set_print_base(remesh_options, mesh.verts.data(), mesh.V(), print_up_axis, cfg.print_base);
            printf("  watertight: solid remesh, band %d, minimum wall %.2f mm (%.1f cells), neck %.2f mm, interior %s, on a %.0f mm print\n",
                   remesh_band, cfg.print_wall, remesh_options.min_wall_cells, 2.0f * cfg.print_wall, cfg.print_interior.c_str(),
                   cfg.print_size);
        }
        remesh_options.band = remesh_band;
        rm = trellis::remesh_narrow_band_dc(mesh.verts.data(), mesh.V(),
                                            mesh.faces.data(), mesh.F(),
                                            bvh, geom_res, remesh_options);
        solid = cfg.watertight && rm.F() > 0;
        if (cfg.watertight && !solid) printf("  watertight: solid remesh produced nothing; falling back to the raw mesh\n");
        // Clean the narrow-band DC output (drop degenerate faces, unify winding), then drop
        // decode floaters (the reference is a single watertight component; ours shattered into
        // 50+ pieces). The faithful QEM simplifier below handles surface smoothing via its
        // quadric + skinny-triangle cost, so no Taubin pre-pass is needed (and none is applied,
        // which keeps the mesh aligned to the voxel PBR volume for correct texture sampling).
        if (rm.F() > 0) {
            if (!solid) trellis::clean_mesh(rm.V(), rm.faces);   // the solid is consistently wound already
            if (!std::getenv("TRELLIS_RETOPO_KEEP_COMPONENTS")) {
                int ndrop = trellis::drop_small_components(rm.verts, rm.faces, 0.02f);
                printf("  remesh postproc: dropped %d floater comps -> V=%d F=%d\n", ndrop, rm.V(), rm.F());
                fflush(stdout);
            }
        }
        const std::vector<float>& sverts = rm.F() > 0 ? rm.verts : mesh.verts;
        const std::vector<int32_t>& sfaces = rm.F() > 0 ? rm.faces : mesh.faces;
        if (cfg.decim > 0) {
            trellis::decimate_cluster(sverts, (int)sverts.size()/3, sfaces, (int)sfaces.size()/3, {}, cfg.decim, dv, df, dp);
        } else if (cfg.decim == 0) {
            dv = sverts; df = sfaces;
        } else {
            // Face budget: --faces / server "faces", else the per-cascade default (issue #43).
            const int qem_target = trellis::qem_face_target(cfg);
            printf("  QEM simplify: F=%d -> target %d faces%s\n", (int)sfaces.size()/3, qem_target,
                   cfg.faces > 0 ? "" : " (default)");
            fflush(stdout);
            // Watertight: only collapses that keep the closed manifold (link condition); the
            // weld + fan fill below would pinch it again, so they are skipped.
            trellis::decimate_qem(sverts, (int)sverts.size()/3, sfaces, (int)sfaces.size()/3,
                                  qem_target, dv, df, /*keep_topology=*/solid);
            if (!solid && !std::getenv("TRELLIS_QEM_PRESERVE_TOPOLOGY") &&
                !std::getenv("TRELLIS_QEM_COLLISION_GUARD")) {
                trellis::weld_vertices(dv, df, nullptr, 1.0f / ((float)geom_res * 8.0f));
                trellis::fill_small_holes(df);
            }
            // Second component pass on the decimated mesh: a hallucinated ground plane
            // survives the dense-mesh drop (it decimates to a large flat slab) but is a
            // small fraction here and disconnected from the body. Ref is a single component.
            if (!std::getenv("TRELLIS_RETOPO_KEEP_COMPONENTS")) {
                int ndrop2 = trellis::drop_small_components(dv, df, 0.03f);
                if (ndrop2) { printf("  decimated postproc: dropped %d more comps -> F=%d\n", ndrop2, (int)df.size()/3); fflush(stdout); }
            }
        }
        if (std::getenv("TRELLIS_RETOPO_SHAPE_REPAIR")) {
            float minimum_angle = 1.0f;
            if (const char* setting = std::getenv("TRELLIS_RETOPO_SHAPE_MIN_ANGLE")) {
                char* end = nullptr;
                minimum_angle = std::strtof(setting, &end);
                if (end == setting || *end || !std::isfinite(minimum_angle) ||
                    minimum_angle <= 0.0f || minimum_angle > 30.0f) {
                    fprintf(stderr,"[trellis] invalid TRELLIS_RETOPO_SHAPE_MIN_ANGLE\n");
                    return 1;
                }
            }
            float maximum_move = 0.001f;
            if (const char* setting = std::getenv("TRELLIS_RETOPO_SHAPE_MAX_MOVE")) {
                char* end = nullptr;
                maximum_move = std::strtof(setting, &end);
                if (end == setting || *end || !std::isfinite(maximum_move) ||
                    maximum_move <= 0.0f || maximum_move > 0.01f) {
                    fprintf(stderr,"[trellis] invalid TRELLIS_RETOPO_SHAPE_MAX_MOVE\n");
                    return 1;
                }
            }
            auto flipped = trellis::flip_skinny_triangles(dv,df,minimum_angle);
            auto smoothed = trellis::smooth_skinny_triangles(dv,df,minimum_angle,maximum_move);
            printf("  shape repair: flips=%d moved=%d collision_rejections=%d max_displacement=%.9g\n",
                   flipped.flips,smoothed.moved,
                   flipped.collision_rejections+smoothed.collision_rejections,
                   smoothed.maximum_displacement);
        }
        if (solid) {
            const int64_t fixed = trellis::repair_for_print(dv, df);
            if (fixed) printf("  watertight: repair pass changed %lld faces\n", (long long)fixed);
            const int apart = trellis::separate_coincident_vertices(dv);
            if (apart) printf("  watertight: moved %d vertices off a position another one holds\n", apart);
            printf("  watertight: mesh    %s\n",
                   trellis::audit_summary(trellis::audit_mesh(dv.data(), (int64_t)dv.size()/3, df.data(), (int64_t)df.size()/3)).c_str());
            // Emitted after the bake, which may add the filament colours to it.
            solid_report = make_print_report(cfg, dv, df, print_up_axis);
            report_pending = true;
            fflush(stdout);
        }
        }   // !texmesh
        const int dV = (int)dv.size()/3, dF = (int)df.size()/3;
        // --normal-map: a second BVH over the remeshed shell (not the decoded `mesh`, whose
        // sub-voxel outer-skin noise the band offset exists to absorb, issue #22) gives the
        // bake a dense normal per texel; the decimated mesh keeps the shell's surface detail
        // at any face budget. Search radius 32 voxels: texels farther from the shell than
        // that (QEM error) fall back to the flat normal and are counted in the log.
        trellis::TriBvh nbvh;
        trellis::NormalSource nsrc;
        if (cfg.normal_map && rm.F() > 0) {
            const double tn0 = now();
            nbvh = trellis::TriBvh::build(rm.verts.data(), rm.V(), rm.faces.data(), rm.F());
            nsrc = trellis::NormalSource{&nbvh, rm.verts.data(), rm.faces.data(), 32.0f / (float)geom_res};
            printf("  normal map: BVH over the remeshed shell (F=%d) in %.1fs\n", rm.F(), now() - tn0);
            fflush(stdout);
        } else if (cfg.normal_map) {
            printf("  normal map: skipped (remesh empty, no dense shell to bake from)\n");
        }
        const trellis::NormalSource* nsp = nsrc.ok() ? &nsrc : nullptr;
        // Texels are shaded straight from the per-voxel PBR volume (trilinear sampling, the
        // reference bake behavior) rather than from decimation-averaged vertex colors, so
        // full material detail survives simplification.
        trellis::VoxelPbr vox{&pbr_coords, &pbr6, pbr_res, texmesh ? nullptr : &bvh};
        const std::vector<float> no_vp;
        trellis::BakedMesh bm = boxuv ? trellis::uv_box_project(dv, dV, df, dF, no_vp, T, &vox, nsp)
                                      : trellis::uv_bake(dv, dV, df, dF, no_vp, T, &vox, nsp);
        if (!boxuv && !bm.ok()) bm = trellis::uv_chart_project(dv, dV, df, dF, no_vp, T, &vox, nsp);
        if (bm.ok()) {
            if (pix) pixal3d_to_trellis_frame(bm.verts);
            if (frame.restore) {
                trellis::restore_mesh_transform(bm.verts, *frame.restore);
                frame.orient_undo.apply(bm.verts);
                if (!bm.tangents.empty()) frame.orient_undo.apply(bm.tangents.data(), bm.tangents.size() / 4, 4);
            }
            trellis::write_glb_textured(outglb.c_str(), bm.verts.data(), (int64_t)bm.verts.size()/3, bm.uv.data(),
                                        bm.faces.data(), (int64_t)bm.faces.size()/3, bm.base.data(), bm.mr.data(), bm.T,
                                        /*double_sided=*/rm.F() == 0, run_seed,
                                        cfg.copyright.empty() ? nullptr : cfg.copyright.c_str(),
                                        /*use_webp=*/cfg.webp != 0,
                                        bm.nrm.empty() ? nullptr : bm.nrm.data(),
                                        bm.tangents.empty() ? nullptr : bm.tangents.data());
            std::string tex = outglb.substr(0, outglb.find_last_of('.')) + "_base.png";
            stbi_write_png(tex.c_str(), bm.T, bm.T, 4, bm.base.data(), bm.T*4);
            if (!bm.nrm.empty()) {
                std::string ntex = outglb.substr(0, outglb.find_last_of('.')) + "_normal.png";
                stbi_write_png(ntex.c_str(), bm.T, bm.T, 4, bm.nrm.data(), bm.T*4);
            }
            if (solid) {
                // What actually went into the GLB: the unwrap splits vertices along chart
                // seams (same positions) and may drop degenerate faces.
                std::vector<float> wv = bm.verts; std::vector<int32_t> wf = bm.faces;
                trellis::weld_exact(wv, wf);
                const trellis::MeshAudit baked = trellis::audit_mesh(wv.data(), (int64_t)wv.size()/3, wf.data(), (int64_t)wf.size()/3);
                printf("  watertight: GLB     %s\n", trellis::audit_summary(baked).c_str());
                // The report was measured before the bake; it must not promise more than the files hold.
                if (report_pending && solid_report.audit.watertight() && !baked.watertight()) {
                    solid_report.audit = baked;
                    solid_report.warnings.insert(solid_report.warnings.begin(),
                                                 "not watertight after the texture bake; the slicer may need to repair it");
                }
            }
            if (texmesh && !cfg.out_3mf.empty()) {
                // Nothing was rebuilt, so the report audits the input's own triangles (welded
                // over the UV seams) at the 3MF's size: a mesh that is not watertight is said so.
                std::vector<float> wv = bm.verts; std::vector<int32_t> wf = bm.faces;
                trellis::weld_exact(wv, wf);
                solid_report = trellis::print_report(wv.data(), (int64_t)wv.size()/3, wf.data(), (int64_t)wf.size()/3,
                                                     print_size, print_up_axis, cfg.print_wall);
                report_pending = true;
            }
            if (!cfg.out_3mf.empty()) {
                const std::vector<float>& pv = bm.verts;   // already z-up (TRELLIS frame)
                const trellis::PrintTexture ptex{bm.uv.data(), bm.base.data(), bm.T};
                trellis::PrintColors pcol;
                if (cfg.print_colors > 0) {
                    const double tc0 = now();
                    trellis::ColorOptions co;
                    co.count = cfg.print_colors;
                    co.speck_mm2 = cfg.print_speck;
                    co.lift = cfg.print_color_lift;
                    co.cell_mm = cfg.print_color_res;
                    pcol = trellis::quantize_print_colors(pv.data(), (int64_t)pv.size()/3, bm.faces.data(),
                                                          (int64_t)bm.faces.size()/3, ptex, print_size, co);
                    size_t split = 0;
                    for (const auto& code : pcol.face_code) split += code.size() > 3;   // more than one leaf
                    printf("  colours: %d filaments, %d patches (specks under %.1f mm2 merged, lift %.2f), %zu triangles"
                           " painted in parts (cells %.2g mm) in %.1fs\n",
                           (int)pcol.palette.size(), pcol.patches, cfg.print_speck, cfg.print_color_lift, split,
                           cfg.print_color_res, now() - tc0);
                    if (report_pending) trellis::set_report_colors(solid_report, pcol);
                }
                if (trellis::write_3mf(cfg.out_3mf.c_str(), pv.data(), (int64_t)pv.size()/3, bm.faces.data(),
                                       (int64_t)bm.faces.size()/3, print_size, &ptex, pcol.ok() ? &pcol : nullptr))
                    printf("      3MF -> %s (%.1f mm, %s)\n", cfg.out_3mf.c_str(), print_size,
                           pcol.ok() ? "filament colours" : "textured");
                else { fprintf(stderr, "[trellis] cannot write %s\n", cfg.out_3mf.c_str()); return 1; }
            }
            if (report_pending && !emit_print_report(cfg, solid_report)) return 1;
            textured = true;
            printf("      textured GLB (atlas %d, +%s%s)\n", bm.T, tex.c_str(), bm.nrm.empty() ? "" : ", +normal map");
        } else printf("      uv_bake failed; falling back to vertex colors\n");
    }
    if (cfg.retopo && !textured) {
        fprintf(stderr,"[trellis] textured POST unavailable for retopo\n");
        return 1;
    }
    if (!allow_untextured_fallback) {
        if (!textured) {
            fprintf(stderr, "[trellis] UV bake failed for textured export\n");
            return 1;
        }
        printf("done in %.1fs -> %s\n", now() - t0, outglb.c_str());
        return 0;
    }
    if (cfg.watertight && !textured) {
        // Geometry-only run (or a failed bake): the same solid pipeline, without the bake.
        trellis::PrintOptions po;
        po.res = geom_res;
        po.band = cfg.band > 0 ? cfg.band : std::max(1, geom_res / 512);
        po.wall_cells = trellis::wall_cells_for(cfg.print_wall, cfg.print_size, geom_res, print_extent(mesh.verts));
        po.faces = cfg.decim == 0 ? 0 : trellis::qem_face_target(cfg);
        po.base = cfg.print_base;
        trellis::parse_print_interior(cfg.print_interior.c_str(), po.interior);
        po.up_axis = print_up_axis;
        trellis::Mesh printable = trellis::make_printable(mesh, po);
        if (printable.F() > 0) {
            mesh = std::move(printable);
            colors.clear();
            printf("  watertight: mesh    %s\n",
                   trellis::audit_summary(trellis::audit_mesh(mesh.verts.data(), mesh.V(), mesh.faces.data(), mesh.F())).c_str());
            if (!emit_print_report(cfg, make_print_report(cfg, mesh.verts, mesh.faces, print_up_axis))) return 1;
        } else printf("  watertight: solid remesh produced nothing; writing the raw mesh\n");
    }
    if (pix) pixal3d_to_trellis_frame(mesh.verts);   // untextured GLB and the .ply
    if (frame.restore) {
        trellis::restore_mesh_transform(mesh.verts, *frame.restore);
        frame.orient_undo.apply(mesh.verts);
    }
    if (!textured) {
        trellis::write_glb(outglb.c_str(), mesh.verts.data(), mesh.V(), mesh.faces.data(), mesh.F(),
                           colors.empty() ? nullptr : colors.data(), run_seed,
                           cfg.copyright.empty() ? nullptr : cfg.copyright.c_str());
        if (!cfg.out_3mf.empty()) {
            if (!trellis::write_3mf(cfg.out_3mf.c_str(), mesh.verts.data(), mesh.V(), mesh.faces.data(), mesh.F(), cfg.print_size)) {
                fprintf(stderr, "[trellis] cannot write %s\n", cfg.out_3mf.c_str());
                return 1;
            }
            printf("      3MF -> %s (%.0f mm%s)\n", cfg.out_3mf.c_str(), cfg.print_size,
                   cfg.print_colors > 0 ? "; no texture, so no filament colours" : "");
        }
    }
    std::string ply = outglb.substr(0, outglb.find_last_of('.')) + ".ply";
    trellis::write_ply(ply.c_str(), mesh.verts.data(), mesh.V(), mesh.faces.data(), mesh.F(), colors.empty() ? nullptr : colors.data());
    printf("done in %.1fs -> %s (+ %s)\n", now() - t0, outglb.c_str(), ply.c_str());
    return 0;
}

// Texture an arbitrary normalized Z-up mesh in [-0.5, 0.5]^3 using TRELLIS.2's
// shape_enc + tex_flow + tex_dec pipeline, then hand off to export_textured_mesh.
// Direct3D-V3's texturing step: the mesh is remeshed on export. --texture-mesh, which keeps the
// input triangles, runs in trellis_run instead (docs/spec/33-texture-only.md).
static int texture_arbitrary_mesh(trellis::Mesh mesh, int geom_res, const trellis::TrellisParams& cfg,
                                  const std::vector<unsigned char>& cutout, int cut_sz,
                                  const std::filesystem::path& retopo_driver,
                                  const std::filesystem::path& retopo_run,
                                  uint32_t run_seed, double t0) {
    const std::string& M = cfg.models;
    const int gpu = cfg.gpu;
    const bool F32 = cfg.f32;
    std::mt19937 rng(run_seed);
    std::normal_distribution<float> randn(0.f, 1.f);
    auto noise = [&](size_t n) { vector<float> v(n); for (auto& x : v) x = randn(rng); return v; };

    {
        int ndrop = trellis::drop_small_components(mesh.verts, mesh.faces, 0.005f);
        if (ndrop) printf("      dropped %d tiny floater comps -> V=%d F=%d\n", ndrop, mesh.V(), mesh.F());
        int nh = trellis::fill_holes(mesh.verts, mesh.faces, 3e-2f);
        if (nh) printf("      filled %d small holes -> V=%d F=%d\n", nh, mesh.V(), mesh.F());
    }

    int tex_res = cfg.tex_res > 0 ? cfg.tex_res : (cfg.hr_res >= 1024 ? 1024 : 512);
    if (tex_res != 512 && tex_res != 1024) tex_res = 512;

    auto encode_and_decode_pbr = [&](int tres, trellis::ShapeLatent& out_enc, std::vector<float>& out_pbr) -> bool {
        printf("[tex 1/4] voxelize mesh to flexible dual grid @res%d (V=%d F=%d)\n", tres, mesh.V(), mesh.F());
        trellis::DualGrid dg = trellis::mesh_to_flexible_dual_grid(
            mesh.verts.data(), mesh.V(), mesh.faces.data(), mesh.F(), tres, /*coords_only=*/false);
        if (dg.coords.empty()) {
            fprintf(stderr, "[trellis] mesh_to_flexible_dual_grid produced no voxels\n");
            return false;
        }
        printf("      dual-grid surface voxels @res%d = %zu\n", tres, dg.coords.size());

        printf("[tex 2/4] FlexiDualGrid shape_enc -> shape SLAT\n");
        {
            trellis::Model m = trellis::Model::load(M + "/shape_enc.gguf", gpu);
            try { out_enc = trellis::shape_encode(m, dg); } catch (...) { m.free(); throw; }
            m.free();
        }
        printf("      encoded SLAT tokens @res%d (grid %d) = %zu (fine=%zu)\n",
               tres, tres / 16, out_enc.coords.size(), out_enc.fine_coords.size());

        if (tres == 1024 && cfg.tex_res <= 0 && !cfg.retopo_dual_pbr && (int)out_enc.coords.size() > cfg.max_tokens) {
            printf("      %zu tokens > max_tokens (%d); retrying texturing @res512\n", out_enc.coords.size(), cfg.max_tokens);
            tres = 512;
            tex_res = 512;
            dg = trellis::mesh_to_flexible_dual_grid(
                mesh.verts.data(), mesh.V(), mesh.faces.data(), mesh.F(), tres, /*coords_only=*/false);
            trellis::Model m = trellis::Model::load(M + "/shape_enc.gguf", gpu);
            try { out_enc = trellis::shape_encode(m, dg); } catch (...) { m.free(); throw; }
            m.free();
            printf("      encoded SLAT tokens @res512 = %zu (fine=%zu)\n", out_enc.coords.size(), out_enc.fine_coords.size());
        }

        printf("[tex 3/4] DINOv3@%d + texture SLAT flow + PBR decode\n", tres);
        vector<float> cond;
        {
            vector<float> chw = trellis::normalize_cutout(cutout, cut_sz, tres);
            trellis::Model dm = trellis::Model::load(M + "/dinov3.gguf", gpu);
            try { cond = trellis::dinov3_encode(dm, chw, tres); } catch (...) { dm.free(); throw; }
            dm.free();
        }
        const int Lc = (int)(cond.size() / 1024);
        vector<float> neg(cond.size(), 0.0f);

        const int tN = (int)out_enc.coords.size();
        vector<float> slat_norm((size_t)32 * tN);
        for (int n = 0; n < tN; ++n)
            for (int c = 0; c < 32; ++c)
                slat_norm[(size_t)c + 32 * n] = (out_enc.feats[(size_t)c + 32 * n] - SHAPE_MEAN[c]) / SHAPE_STD[c];

        vector<float> texlat;
        {
            const std::string tflow = M + (tres == 1024 ? "/tex_flow_1024.gguf" : "/tex_flow_512.gguf");
            trellis::Model m = trellis::Model::load(tflow, gpu);
            trellis::DiTParams p; p.in_ch = 64; p.out_ch = 32; p.d_cond = 1024; p.cast_f32 = F32;
            trellis::DitRunner* run = trellis::make_sparse_runner(m, p, out_enc.coords, Lc);
            trellis::FlowFwd fwd = [&](const vector<float>& st, float ts, const trellis::FlowCond& c) {
                vector<float> x64((size_t)64 * tN);
                for (int n = 0; n < tN; ++n) {
                    for (int k = 0; k < 32; ++k) x64[(size_t)k + 64 * n] = st[(size_t)k + 32 * n];
                    for (int k = 0; k < 32; ++k) x64[(size_t)32 + k + 64 * n] = slat_norm[(size_t)k + 32 * n];
                }
                return run->forward(x64, ts, c);
            };
            trellis::SamplerParams sp; sp.steps = (cfg.steps > 0 ? cfg.steps : 12); sp.guidance_strength = 1.0f; sp.guidance_rescale = 0.0f; sp.gi0 = 0.6f; sp.gi1 = 0.9f; sp.rescale_t = 3.0f;
            texlat = trellis::sample_flow(fwd, noise((size_t)32 * tN),
                                          trellis::FlowCond(cond.data()), trellis::FlowCond(neg.data()), sp);
            delete run; m.free();
        }
        for (int n = 0; n < tN; ++n)
            for (int c = 0; c < 32; ++c)
                texlat[(size_t)c + 32 * n] = texlat[(size_t)c + 32 * n] * TEX_STD[c] + TEX_MEAN[c];

        const int Mv = (int)out_enc.fine_coords.size();
        out_pbr.resize((size_t)Mv * 6);
        {
            trellis::Model decoder = trellis::Model::load(M + "/tex_dec.gguf", gpu);
            vector<float> pbr = trellis::tex_decode(decoder, texlat, out_enc.coords, out_enc.subs);
            decoder.free();
            auto cl = [](float v) { return v < 0.f ? 0.f : (v > 1.f ? 1.f : v); };
            for (int i = 0; i < Mv; ++i)
                for (int k = 0; k < 6; ++k)
                    out_pbr[(size_t)i * 6 + k] = cl(pbr[(size_t)k + 6 * i] * 0.5f + 0.5f);
        }
        std::vector<std::vector<uint8_t>>().swap(out_enc.subs);
        printf("      PBR voxels=%d @res%d\n", Mv, tres);
        return true;
    };

    const auto texture_rng = rng;
    trellis::ShapeLatent enc;
    vector<float> pbr6;
    if (!encode_and_decode_pbr(tex_res, enc, pbr6)) return 1;

    const std::string retopo_dual_post = (retopo_run / "dual-high.post").string();
    const char* dual_pbr_path = cfg.retopo_dual_pbr ? retopo_dual_post.c_str() : std::getenv("TRELLIS_DUMP_DUAL_PBR_POST");
    trellis::ShapeLatent enc_dual;
    vector<float> dual_pbr6;
    if (dual_pbr_path && *dual_pbr_path) {
        if (tex_res != 512) {
            fprintf(stderr, "[trellis] dual PBR requires --tex-res 512 for primary PBR (got %d)\n", tex_res);
            return 1;
        }
        rng = texture_rng;
        printf("[tex dual] decoding secondary 1024 PBR volume on the same geometry\n");
        if (!encode_and_decode_pbr(1024, enc_dual, dual_pbr6)) return 1;
    }

    printf("[tex 4/4] postprocess + %s -> %s\n",
           cfg.retopo ? "gated quad retopology + exact-UV atlas" : "watertight remesh + UV PBR bake",
           cfg.output.c_str());
    vector<float> no_colors;
    return export_textured_mesh(mesh, geom_res, enc.fine_coords, pbr6, tex_res,
                                dual_pbr6.empty() ? nullptr : &enc_dual.fine_coords,
                                dual_pbr6.empty() ? nullptr : &dual_pbr6,
                                1024, dual_pbr_path, no_colors, cfg,
                                /*pix=*/false, InputFrame{},
                                retopo_driver, retopo_run, run_seed, t0,
                                /*allow_untextured_fallback=*/false);
}

// Run Direct3D-V3 sparse voxel geometry pipeline (+ optional TRELLIS.2 PBR texturing).
static int run_direct3d_pipeline(const trellis::TrellisParams& cfg,
                                 const std::string& requested_backend,
                                 const std::filesystem::path& retopo_driver,
                                 const std::filesystem::path& retopo_run,
                                 uint32_t run_seed, double t0) {
    const std::string& M = cfg.models;
    const int gpu = cfg.gpu;
    const bool F32 = cfg.f32;
    const bool bg_on_cpu = backend_is_htp(requested_backend);
    const int target_res = cfg.cascade ? cfg.hr_res : 512;

    printf("[d3d 1/4] preprocess reference image(s)\n");
    int rgb_sz = 0;
    auto rgb_cutout = make_cutout(cfg.image, M, gpu, cfg.birefnet, bg_on_cpu, rgb_sz);
    if (rgb_cutout.empty()) return 1;

    int geom_sz = rgb_sz;
    std::vector<unsigned char> geom_cutout;
    if (!cfg.geom_image.empty()) {
        printf("      using --geom-image %s for Direct3D-V3 geometry\n", cfg.geom_image.c_str());
        geom_cutout = make_cutout(cfg.geom_image, M, gpu, cfg.birefnet, bg_on_cpu, geom_sz);
        if (geom_cutout.empty()) return 1;
    } else {
        geom_cutout = rgb_cutout;
    }

    // Stage 1: Obtain aligned coarse mesh in Direct3D-V3 Y-up space (+X right, +Y up, +Z front).
    trellis::Mesh cur_mesh;
    if (!cfg.coarse_mesh.empty()) {
        printf("[d3d 2/4] load coarse mesh %s\n", cfg.coarse_mesh.c_str());
        std::string err;
        if (!trellis::load_mesh(cfg.coarse_mesh, cur_mesh, err)) {
            fprintf(stderr, "[d3d] %s\n", err.c_str());
            return 1;
        }
        printf("      coarse mesh V=%d F=%d\n", cur_mesh.V(), cur_mesh.F());
    } else {
        printf("[d3d 2/4] generate Stage-1 coarse mesh via TRELLIS.2 res-512\n");
        std::mt19937 rng(run_seed);
        std::normal_distribution<float> randn(0.f, 1.f);
        auto noise = [&](size_t n) { vector<float> v(n); for (auto& x : v) x = randn(rng); return v; };

        vector<float> chw = trellis::normalize_cutout(rgb_cutout, rgb_sz, 512);
        vector<float> cond;
        {
            trellis::Model dm = trellis::Model::load(M + "/dinov3.gguf", gpu);
            try { cond = trellis::dinov3_encode(dm, chw, 512); } catch (...) { dm.free(); throw; }
            dm.free();
        }
        const int Lc = (int)(cond.size() / 1024);
        vector<float> neg(cond.size(), 0.0f);

        vector<std::array<int, 3>> coords;
        {
            trellis::Model m = trellis::Model::load(M + "/ss_flow.gguf", gpu);
            trellis::DiTParams p; p.in_ch = 8; p.out_ch = 8; p.d_cond = 1024; p.cast_f32 = F32;
            trellis::DitRunner* run = trellis::make_dense_runner(m, p, 16, Lc);
            trellis::FlowFwd fwd = [&](const vector<float>& x, float ts, const trellis::FlowCond& c) { return run->forward(x, ts, c); };
            trellis::SamplerParams sp; sp.steps = (cfg.steps > 0 ? cfg.steps : 12); sp.guidance_strength = cfg.gss; sp.guidance_rescale = 0.7f; sp.gi0 = 0.6f; sp.gi1 = 1.0f; sp.rescale_t = 5.0f;
            vector<float> z = trellis::sample_flow(fwd, noise(8 * 4096),
                                                   trellis::FlowCond(cond.data()), trellis::FlowCond(neg.data()), sp);
            delete run; m.free();
            vector<float> zdec(8 * 4096);
            for (int c = 0; c < 8; ++c) for (int sp2 = 0; sp2 < 4096; ++sp2) zdec[(size_t)c * 4096 + sp2] = z[c + 8 * sp2];
            const std::string saved_backend = trellis::g_backend;
            const bool ss_dec_on_cpu = backend_is_htp(requested_backend);
            if (ss_dec_on_cpu) trellis::g_backend = "CPU";
            trellis::Model d = trellis::Model::load(M + "/ss_dec.gguf", ss_dec_on_cpu ? -1 : gpu);
            trellis::g_backend = saved_backend;
            vector<float> logits = trellis::ss_decode(d, zdec); d.free();
            coords = trellis::ss_coords(logits, 64, 32);
        }
        if (coords.empty()) { fprintf(stderr, "[d3d] Stage-1 SS produced no voxels\n"); return 1; }

        vector<float> slat_dn;
        {
            const int n = (int)coords.size();
            trellis::Model m = trellis::Model::load(M + "/shape_flow_512.gguf", gpu);
            trellis::DiTParams p; p.in_ch = 32; p.out_ch = 32; p.d_cond = 1024; p.cast_f32 = F32;
            trellis::DitRunner* run = trellis::make_sparse_runner(m, p, coords, Lc);
            trellis::FlowFwd fwd = [&](const vector<float>& x, float ts, const trellis::FlowCond& c) { return run->forward(x, ts, c); };
            trellis::SamplerParams sp; sp.steps = (cfg.steps > 0 ? cfg.steps : 12); sp.guidance_strength = cfg.gsh; sp.guidance_rescale = 0.5f; sp.gi0 = 0.6f; sp.gi1 = 1.0f; sp.rescale_t = 3.0f;
            vector<float> sn = trellis::sample_flow(fwd, noise((size_t)32 * n),
                                                    trellis::FlowCond(cond.data()), trellis::FlowCond(neg.data()), sp);
            delete run; m.free();
            slat_dn.resize(sn.size());
            for (int i = 0; i < n; ++i)
                for (int c = 0; c < 32; ++c)
                    slat_dn[(size_t)c + 32 * i] = sn[(size_t)c + 32 * i] * SHAPE_STD[c] + SHAPE_MEAN[c];
        }
        {
            trellis::Model m = trellis::Model::load(M + "/shape_dec.gguf", gpu);
            trellis::ShapeOut so = trellis::shape_decode(m, slat_dn, coords, 512);
            m.free();
            cur_mesh = trellis::dual_grid_to_mesh(so);
        }
        // Remesh the raw TRELLIS.2 Stage-1 dual-grid decode into a clean exterior shell so
        // Direct3D-V3 does not waste patches on internal walls or cavities.
        {
            trellis::fill_holes(cur_mesh.verts, cur_mesh.faces, 3e-2f);
            trellis::weld_vertices(cur_mesh.verts, cur_mesh.faces, nullptr, 1.0f / (512.0f * 8.0f));
            trellis::fill_small_holes(cur_mesh.faces);
            trellis::TriBvh sbvh = trellis::TriBvh::build(cur_mesh.verts.data(), cur_mesh.V(),
                                                          cur_mesh.faces.data(), cur_mesh.F());
            trellis::Mesh srm = trellis::remesh_narrow_band_dc(cur_mesh.verts.data(), cur_mesh.V(),
                                                               cur_mesh.faces.data(), cur_mesh.F(),
                                                               sbvh, 512, 1);
            if (srm.F() > 0) {
                trellis::clean_mesh(srm.V(), srm.faces);
                trellis::drop_small_components(srm.verts, srm.faces, 0.02f);
                cur_mesh = std::move(srm);
            }
        }
        // Convert TRELLIS.2 Z-up (x, y, z) -> Direct3D-V3 Y-up (x, z, -y).
        for (int i = 0; i < cur_mesh.V(); ++i) {
            float oy = cur_mesh.verts[3 * i + 1], oz = cur_mesh.verts[3 * i + 2];
            cur_mesh.verts[3 * i + 1] = oz;
            cur_mesh.verts[3 * i + 2] = -oy;
        }
        printf("      Stage-1 coarse mesh V=%d F=%d\n", cur_mesh.V(), cur_mesh.F());
    }

    // Stage 2: Direct3D-V3 cascade (512 [-> 1024 [-> 1536]]).
    const int all_stages[3] = { 512, 1024, 1536 };
    printf("[d3d 3/4] Direct3D-V3 latent-free voxel cascade up to %d^3\n", target_res);
    for (int st : all_stages) {
        if (st > target_res) break;
        const std::string ckpt = M + "/d3dv3_" + std::to_string(st) + ".gguf";
        trellis::Model m = trellis::Model::load(ckpt, gpu);
        trellis::D3DParams p = trellis::parse_d3d_config(m);
        p.cast_f32 = F32;
        if (cfg.d3d_steps > 0) p.steps = cfg.d3d_steps;
        if (cfg.d3d_cfg >= 0.0f) p.guidance_scale = cfg.d3d_cfg;

        float fit = 1.0f;
        auto patch_coords = trellis::d3d_mesh_patches(cur_mesh, p.resolution, p.patch_size, cfg.d3d_max_tokens, &fit);
        printf("      stage %d^3: depth=%d C_dec=%d patches=%zu (max_tokens=%d) image=%d\n",
               p.resolution, p.depth, p.decoder_hidden_size, patch_coords.size(), cfg.d3d_max_tokens, p.image_size);
        if (fit < 1.0f)
            printf("      object shrunk to %.0f%% of the grid to fit max_tokens: about %d^3 effective; raise"
                   " --d3d-max-tokens for more detail\n", 100.0f * fit, (int)(fit * (float)p.resolution));

        vector<float> cond;
        {
            vector<float> chw = trellis::normalize_cutout_direct3d(geom_cutout, geom_sz, p.image_size);
            trellis::Model dm = trellis::Model::load(M + "/dinov3_vithplus.gguf", gpu);
            try { cond = trellis::dinov3_vithplus_encode(dm, chw, p.image_size); } catch (...) { dm.free(); throw; }
            dm.free();
        }
        const int Lc = (int)(cond.size() / p.context_dim);
        vector<float> uncond(cond.size(), 0.0f);

        trellis::D3DRunner runner(m, p, patch_coords, Lc);
        vector<float> sdf = trellis::d3d_sample_x0(runner, p, cond.data(), uncond.data(), run_seed);
        m.free();

        cur_mesh = trellis::d3d_sparse_mc(sdf, patch_coords, p.resolution, p.patch_size, p.mc_threshold);
        printf("      stage %d^3 mesh: V=%d F=%d\n", p.resolution, cur_mesh.V(), cur_mesh.F());
    }

    // Convert Direct3D-V3 Y-up -> TRELLIS Z-up canonical cube [-0.5, 0.5]^3.
    trellis::MeshNorm d3d_norm;
    if (!trellis::normalize_mesh_trellis(cur_mesh, d3d_norm)) {
        fprintf(stderr, "[d3d] Direct3D-V3 produced a degenerate mesh\n");
        return 1;
    }

    if (cfg.texture) {
        printf("[d3d 4/4] texturing Direct3D-V3 mesh via TRELLIS.2 PBR pipeline\n");
        return texture_arbitrary_mesh(std::move(cur_mesh), target_res, cfg, rgb_cutout, rgb_sz,
                                      retopo_driver, retopo_run, run_seed, t0);
    }

    int ndrop = trellis::drop_small_components(cur_mesh.verts, cur_mesh.faces, 0.005f);
    if (ndrop) printf("      dropped %d tiny floater comps -> V=%d F=%d\n", ndrop, cur_mesh.V(), cur_mesh.F());
    if (cfg.watertight) {   // --watertight / --3mf: the shared exporter's geometry-only solid path
        const std::vector<std::array<int,3>> no_coords;
        const vector<float> no_pbr;
        vector<float> no_colors;
        return export_textured_mesh(cur_mesh, target_res, no_coords, no_pbr, target_res, nullptr, nullptr, 0, nullptr,
                                    no_colors, cfg, /*pix=*/false, InputFrame{}, retopo_driver, retopo_run,
                                    run_seed, t0, /*allow_untextured_fallback=*/true);
    }
    printf("[d3d 4/4] write clay mesh %s\n", cfg.output.c_str());
    trellis::write_glb(cfg.output.c_str(), cur_mesh.verts.data(), cur_mesh.V(),
                       cur_mesh.faces.data(), cur_mesh.F(), nullptr, run_seed,
                       cfg.copyright.empty() ? nullptr : cfg.copyright.c_str());
    printf("done in %.1fs -> %s (V=%d F=%d)\n", now() - t0, cfg.output.c_str(), cur_mesh.V(), cur_mesh.F());
    return 0;
}

// The `resolution` a flow GGUF embeds in trellis.config_json, read from the metadata only (no
// weight upload). Only the reference-compatible multi-view presets (ref-z / ref-x) need it:
// the reference normalises sparse coords by the flow model's resolution, not the coords' grid.
static int flow_model_resolution(const std::string& path) {
    gguf_init_params gp{}; gp.no_alloc = true; gp.ctx = nullptr;
    gguf_context* g = gguf_init_from_file(path.c_str(), gp);
    if (!g) return 0;
    int res = 0;
    const int64_t k = gguf_find_key(g, "trellis.config_json");
    if (k >= 0) {
        const std::string js = gguf_get_val_str(g, k);
        const size_t at = js.find("\"resolution\"");
        if (at != std::string::npos) {
            const size_t c = js.find(':', at);
            if (c != std::string::npos) res = std::atoi(js.c_str() + c + 1);
        }
    }
    gguf_free(g);
    return res;
}

// The conditioning of one stage: one positive per view (view 0 = the primary image) and the
// shared all-zero negative.
struct CondSet {
    std::vector<const float*> pos;
    const float* neg = nullptr;
    int lc = 0;
};

// Quantize fine coords @src_res to the HR token grid (hr_res/16) with the reference's adaptive
// token-budget backoff: start at hr_target and step -128 while the unique token count would reach
// max_tok, never below the floor (1024 for targets >= 1024, else 512). The floor resolution is
// always quantized before stopping, so coords and decode resolution stay consistent.
//
// The two families quantize DIFFERENTLY, and it matters far more than it looks.
// TRELLIS.2 floors `u * grid` -- a cell quantizer, and the coords only feed RoPE, where a
// half-cell offset is a smooth reparameterization. Pixal3D rounds `u * (grid - 1)`, because for
// it the token index ALSO selects which projection-grid node the token samples the image at, and
// that grid is the endpoint-inclusive linspace(-1, 1, grid): rounding to the nearest node is what
// keeps the pixel-aligned sample registered. (Pixal3D's own sample_shape_slat_cascade still
// carries the TRELLIS.2 form, but run() never calls it -- that dead helper is what this port
// originally followed.)
//
// Using the wrong one is not a smooth warp but a step function: at grid 64 it moves 25% of
// coordinates a full cell along each axis, in stripes of period 8, so 58% of tokens are
// misregistered on at least one axis. A cell is 16 res-1024 voxels -- one ViT-L/16 patch at
// S=1024. The silhouette survives on the global tokens; the fine detail does not, and the decode
// comes out speckled.
static std::vector<std::array<int,3>> quantize_with_backoff(const std::vector<std::array<int,3>>& fine,
                                                            int src_res, int hr_target, int max_tok,
                                                            bool pix, int& hr_res_out) {
    const int floor_res = hr_target >= 1024 ? 1024 : 512;
    int hr_res = hr_target;
    for (;;) {
        const int gi = hr_res / 16;          // integral grid (ref's hr_resolution//16)
        const float g = pix ? (float)(gi - 1) : (float)gi;
        const float sr = (float)src_res;
        auto qz = [&](float c) { return pix ? (int)lrintf((c + 0.5f) / sr * g)
                                           : (int)((c + 0.5f) / sr * g); };
        std::set<std::array<int,3>> q;
        for (auto& c : fine) q.insert({ qz((float)c[0]), qz((float)c[1]), qz((float)c[2]) });
        if ((int)q.size() < max_tok || hr_res <= floor_res) {
            printf("      fine coords @res%d=%d -> quantized @res%d (grid %d) = %d tokens\n",
                   src_res, (int)fine.size(), hr_res, gi, (int)q.size());
            hr_res_out = hr_res;
            return std::vector<std::array<int,3>>(q.begin(), q.end());
        }
        printf("      res%d (grid %d) -> %d tokens >= %d, backing off -128\n",
               hr_res, gi, (int)q.size(), max_tok);
        hr_res = std::max(floor_res, hr_res - 128);
    }
}

int trellis_run(const trellis::TrellisParams& cfg) {
    namespace fs = std::filesystem;
    fs::path retopo_driver, retopo_run;
    if (cfg.retopo) {
#if !defined(__linux__) && !defined(_WIN32)
        fprintf(stderr,"[trellis] native retopo launch is supported on Linux and Windows\n");
        return 1;
#else
        if (!cfg.texture || cfg.bg_only || std::getenv("TRELLIS_STOP_AFTER_POST_DUMP")) {
            fprintf(stderr,"[trellis] retopo needs textured generation through the POST stage\n");
            return 1;
        }
        if ((cfg.retopo_grid!=512 && cfg.retopo_grid!=1024 && cfg.retopo_grid!=1536) ||
            cfg.retopo_first_faces<0 || cfg.retopo_final_faces<=0 ||
            (cfg.retopo_atlas!=1024 && cfg.retopo_atlas!=2048 && cfg.retopo_atlas!=4096)) {
            fprintf(stderr,"[trellis] invalid retopo settings\n");
            return 1;
        }
        std::error_code ec;
#ifdef _WIN32
        retopo_driver=trellis::retopo_process::executable_directory()/"trellis-retopo-atlas.exe";
        const bool driver_available=fs::is_regular_file(retopo_driver,ec);
#else
        retopo_driver=fs::canonical("/proc/self/exe",ec).parent_path()/"trellis-retopo-atlas";
        const bool driver_available=!ec && access(retopo_driver.c_str(),X_OK)==0;
#endif
        if (ec || !driver_available) {
            fprintf(stderr,"[trellis] retopo driver unavailable: %s\n",retopo_driver.string().c_str());
            return 1;
        }
        const fs::path root=fs::absolute(cfg.retopo_workdir);
        fs::create_directories(root,ec);
        if (ec) {
            fprintf(stderr,"[trellis] cannot create retopo workdir: %s\n",ec.message().c_str());
            return 1;
        }
#ifdef _WIN32
        std::random_device random;
        bool created=false;
        for (int attempt=0;attempt<64 && !created;++attempt) {
            const uint64_t nonce=(uint64_t(random())<<32)|random();
            retopo_run=root/("run-"+std::to_string(nonce));
            created=fs::create_directory(retopo_run,ec);
            if (ec && ec!=std::errc::file_exists) break;
            ec.clear();
        }
        if (!created) {
            fprintf(stderr,"[trellis] cannot create retopo run directory: %s\n",ec.message().c_str());
            return 1;
        }
#else
        std::string pattern=(root/"run-XXXXXX").string();
        std::vector<char> mutable_pattern(pattern.begin(),pattern.end());
        mutable_pattern.push_back('\0');
        const char* created=mkdtemp(mutable_pattern.data());
        if (!created) {
            fprintf(stderr,"[trellis] cannot create retopo run directory\n");
            return 1;
        }
        retopo_run=created;
#endif
#endif
    }
    // Unbuffered, not line-buffered: MSVCRT treats _IOLBF as full buffering, which
    // swallows stage progress when piped (e.g. under Lemonade) if the process crashes.
    setvbuf(stdout, nullptr, _IONBF, 0);
    uint32_t run_seed = cfg.seed;
    if (run_seed == 0) {
        std::random_device rd;
        run_seed = (uint32_t(rd()) << 16) ^ uint32_t(rd()) ^
                   uint32_t(std::chrono::high_resolution_clock::now().time_since_epoch().count());
        if (run_seed == 0) run_seed = 1;
        fprintf(stderr, "[trellis] generating model with seed %u (auto)\n", run_seed);
    } else {
        fprintf(stderr, "[trellis] generating model with seed %u\n", run_seed);
    }
    // Publish the cross-module flags this run wants (modules read them with an env fallback).
    const bool F32 = cfg.f32; trellis::g_sparse_cast_f32 = F32;  // f16 default (rope bug was the real issue)
    trellis::g_no_fa = cfg.no_fa;
    // CLI flags win over environment switches and the HTP-specific fast default.
    std::string requested_backend = cfg.backend;
    if (requested_backend.empty()) {
        if (const char* e = std::getenv("TRELLIS_BACKEND")) requested_backend = e;
    }
    const bool fa_f32_env = std::getenv("TRELLIS_FA_F32") != nullptr;
    const bool fa_fast_env = std::getenv("TRELLIS_FA_FAST") != nullptr;
    const bool fa_auto_htp = cfg.fa_fast < 0 && !fa_f32_env && !fa_fast_env &&
                             backend_is_htp(requested_backend);
    if (cfg.fa_fast >= 0) {
        trellis::g_fa_fast = cfg.fa_fast;
    } else if (fa_f32_env) {
        trellis::g_fa_fast = 0;
    } else if (fa_fast_env) {
        trellis::g_fa_fast = 1;
    } else {
        // An empty requested backend is genuinely auto-selected later by Model::load;
        // leave the policy unresolved so sdpa can inspect that model's actual backend.
        trellis::g_fa_fast = requested_backend.empty() ? -1 : (fa_auto_htp ? 1 : 0);
    }
    trellis::g_require_gpu = cfg.require_gpu;
    trellis::g_cpu_threads = cfg.threads;
    trellis::g_backend = cfg.backend;
    trellis::set_verbose(cfg.verbose);
    trellis::set_sched_mode(cfg.sched);
    trellis::set_vulkan_fallback_mode(cfg.vulkan_fallback);
    if (!cfg.no_fa) {
        if (trellis::g_fa_fast < 0) {
            fprintf(stderr, "[trellis] FlashAttention precision: auto (F16 fast on HTP; BF16/F32 otherwise)\n");
        } else {
            fprintf(stderr, "[trellis] FlashAttention precision: %s%s\n",
                    trellis::g_fa_fast ? "F16 fast" : "BF16 K/V + F32 accumulation",
                    fa_auto_htp ? " (HTP default)" : "");
        }
    }
    const std::string& outglb = cfg.output;
    const std::string& M = cfg.models;
    const int gpu = cfg.gpu;
    const bool cascade = cfg.cascade;   // 1024 cascade is the TRELLIS default; --res 512 forces the light path

    // Views. resolve_views also rejects what the selected family cannot do.
    std::vector<trellis::ViewSpec> views;
    trellis::BlendParams blend;
    {
        std::string err;
        if (!trellis::resolve_views(cfg, views, err) || !trellis::blend_params_of(cfg, blend, err)) {
            fprintf(stderr, "[trellis] %s\n", err.c_str());
            return 1;
        }
    }
    const int V = (int)views.size();
    const bool pix = cfg.family == trellis::ModelFamily::Pixal3D;
    // Two multi-view mechanisms: TRELLIS.2 blends one flow forward per view (blend_mv), Pixal3D
    // averages the views' projected features into ONE conditioning (pix_mv) and never blends.
    const bool pix_mv = trellis::pixal3d_multiview(cfg, views.size());
    const bool blend_mv = V > 1 && !pix;
    auto mv_on = [&](unsigned bit) { return blend_mv && (cfg.mv_stages & bit) != 0; };
    if (blend_mv) {
        printf("[mv] %d views, front-axis %s, tau %.2f, yaw offset %.1f, stages%s%s%s\n", V,
               trellis::front_axis_name(blend.front), blend.temperature, blend.yaw_offset,
               (mv_on(1) && cfg.refine_mesh.empty()) ? " ss" : "", mv_on(2) ? " shape" : "", mv_on(4) ? " tex" : "");
        for (int v = 0; v < V; ++v) {
            const auto d = trellis::view_dir_grid(views[v].az_deg, views[v].el_deg, blend);
            printf("      view %d: %s  az %.1f el %.1f -> grid dir (%+.3f, %+.3f, %+.3f)\n", v,
                   views[v].image.c_str(), views[v].az_deg, views[v].el_deg, d[0], d[1], d[2]);
        }
    }

    // --model pixal3d. Everything below the conditioning — sampler schedules, guidance, the SS /
    // shape / texture decoders, the remesh and the bake — is shared with TRELLIS.2; only how the
    // image enters each DiT changes. See pixal3d.h.
    // Both families live in ONE model directory. The flows and NAF are family-specific and carry
    // a `pixal3d_` prefix; the decoders, DINOv3 and BiRefNet are byte-identical between the two
    // and keep their plain names, so adding Pixal3D to an existing TRELLIS.2 set is 5 new files
    // rather than a second copy of everything.
    // Several posed views use their own flows (pixal3d_mv_*), trained on the averaged features; the
    // single-view ones have never seen them, so a missing file is an error rather than a fallback.
    const std::string FP = pix_mv ? "/pixal3d_mv_" : pix ? "/pixal3d_" : "/";
    trellis::CameraParams cam;
    trellis::PosedRig rig;                  // pix_mv: poses and FOVs, final once the views are framed
    vector<trellis::CameraParams> cams;     // pix_mv: one projection camera per view
    if (pix_mv) {
        vector<std::string> need = { "ss_flow", "shape_flow_512" };
        if (cascade) { need.push_back("shape_flow_1024"); if (cfg.texture) need.push_back("tex_flow_1024"); }
        std::string missing;
        if (!cfg.bg_only)
            for (const std::string& n : need) {
                if (FILE* f = fopen((M + FP + n + ".gguf").c_str(), "rb")) fclose(f);
                else missing += " pixal3d_mv_" + n + ".gguf";
            }
        if (!missing.empty())
            throw std::runtime_error("Pixal3D multi-view needs its own weights; not found in " + M + ":" + missing +
                                     " (convert upstream's *_mv checkpoints, see docs/pixal3d/README.md)");
        if (!cfg.transforms.empty()) {
            std::string err;
            if (!trellis::load_transforms(cfg.transforms, rig, err)) { fprintf(stderr, "[trellis] %s\n", err.c_str()); return 1; }
        } else {
            rig = trellis::pixal3d_orbit_rig(views, cfg.fov_deg > 0.0f ? cfg.fov_deg * 3.14159265358979f / 180.0f
                                                                       : trellis::kPixal3dMvFov,
                                             cfg.mesh_scale, cfg.extend_pixel);
        }
        printf("[trellis] model family: pixal3d multi-view (%d view%s, %s framing, mesh scale %.2f)\n", V, V > 1 ? "s" : "",
               !cfg.transforms.empty() ? "transforms.json" : cfg.mv_source_framing ? "source" : "shared", rig.mesh_scale);
        const double dev = trellis::pixal3d_main_view_deviation(rig);
        if (dev > 1e-4)
            printf("      [warn] view 0 (%s) is not the canonical front view (max deviation %.3g): the model will be"
                   " posed in that view's frame\n", views[0].image.c_str(), dev);
    } else if (pix) {
        constexpr float PIXAL3D_DEFAULT_FOV = 0.8575560450553894f;   // radians (~49.13 deg)
        const float fov = cfg.fov_deg > 0.0f ? cfg.fov_deg * 3.14159265358979f / 180.0f
                                             : PIXAL3D_DEFAULT_FOV;
        // The distance is derived at 512 on purpose: the projection is resolution-independent
        // once normalized, so one camera serves both the 512 and the 1024 stages.
        cam = trellis::pixal3d_camera(fov, cfg.mesh_scale, 512, cfg.extend_pixel);
        printf("[trellis] model family: pixal3d (fov %.2f deg, distance %.4f, mesh scale %.2f, extend %d px)\n",
               fov * 180.0f / 3.14159265358979f, cam.distance, cam.mesh_scale, cfg.extend_pixel);
        if (cfg.fov_deg <= 0.0f)
            printf("      (using Pixal3D's default FOV — MoGe-2 estimation is not ported; pass"
                   " --fov if the object's perspective is noticeably wider or flatter)\n");
    }

    std::mt19937 rng(run_seed); std::normal_distribution<float> randn(0.f, 1.f);
    auto noise = [&](size_t n){ vector<float> v(n); for (auto& x : v) x = randn(rng); return v; };
    double t0 = now();

    // Direct3D-V3 geometry refiner mode (--model direct3d / --direct3d). Single-image: resolve_views
    // checked it, and the image may have come from --image or --view.
    if (cfg.family == trellis::ModelFamily::Direct3D || cfg.direct3d) {
        trellis::TrellisParams d3d = cfg;
        d3d.image = views[0].image;
        return run_direct3d_pipeline(d3d, requested_backend, retopo_driver, retopo_run, run_seed, t0);
    }

    // --refine-mesh: load and normalise the mesh up front so a bad file fails before any model
    // is loaded (docs/spec/31-mesh-refine.md).
    // --texture-mesh (docs/spec/33-texture-only.md) shares the mesh loading with refine; the input
    // triangles are kept (texmesh_in) and painted, nothing about the geometry is generated.
    const bool refine = !cfg.refine_mesh.empty();
    const bool texmesh = !cfg.texture_mesh.empty();
    trellis::Mesh refine_in;
    trellis::MeshNorm refine_norm;
    bool refine_encoder = false;
    trellis::Mesh texmesh_in;          // the input mesh, normalised (grid frame): the bake target
    float texmesh_size = 0;            // its longest side in millimetres (for the 3MF)
    trellis::AxisMap orient_undo;      // undoes --mesh-up / --mesh-yaw's turn on output (grid axes)
    if (refine || texmesh) {
        std::string err;
        const std::string& path = texmesh ? cfg.texture_mesh : cfg.refine_mesh;
        trellis::MeshOrient orient;
        trellis::parse_mesh_up(cfg.mesh_up, orient.up);   // validated by the argument parsers
        orient.yaw = cfg.mesh_yaw;
        // Thrown, not returned: trellis-server passes the text on to the client.
        if (!trellis::load_mesh(path, refine_in, err, orient)) throw std::runtime_error(err);
        orient_undo = trellis::mesh_orient_undo_grid(path, orient);
        printf("[mesh] %s: up %s, turn %d deg; the file's %s side faces the front\n", path.c_str(),
               cfg.mesh_up.c_str(), cfg.mesh_yaw, trellis::mesh_front_axis(path, orient).c_str());
        if (!trellis::normalize_mesh_trellis(refine_in, refine_norm))
            throw std::runtime_error("the mesh is empty or flat (zero extent): " + path);
        FILE* ef = fopen((M + "/shape_enc.gguf").c_str(), "rb");
        const bool have_enc = ef != nullptr;
        if (ef) fclose(ef);
        if (texmesh) {
            if (!have_enc)
                throw std::runtime_error("painting a mesh needs " + M + "/shape_enc.gguf (convert it with"
                                         " tools/convert.py shape_enc)");
            // STL / OBJ carry no unit: read as millimetres. glTF is in metres.
            const std::string ext = path.size() >= 4 ? path.substr(path.size() - 4) : path;
            const bool gltf = ext == ".glb" || ext == "gltf" || ext == ".GLB" || ext == "GLTF";
            texmesh_size = (0.99999f / refine_norm.scale) * (gltf ? 1000.0f : 1.0f);
            texmesh_in = refine_in;
            const int R = cascade ? cfg.hr_res : 512;
            printf("[texture-mesh] %s: V=%d F=%d, %.1f mm, texture at res %d (%s); geometry kept as is\n",
                   path.c_str(), refine_in.V(), refine_in.F(), texmesh_size, R,
                   R == 512 ? "tex_flow_512" : "tex_flow_1024");
        }
        if (cfg.refine_coords == 1 && !have_enc) {
            fprintf(stderr, "[trellis] --refine-coords encoder needs %s/shape_enc.gguf"
                            " (convert it with tools/convert.py shape_enc, or use --refine-coords voxel)\n", M.c_str());
            return 1;
        }
        refine_encoder = cfg.refine_coords == 1 || (cfg.refine_coords < 0 && have_enc);
        if (cfg.refine_coords < 0 && !have_enc)
            printf("[refine] shape_enc.gguf not found -- using voxel coords\n");
        if (refine && cfg.retopo && cfg.refine_restore) {
            // The retopo driver writes its own GLB from the POST dump, in the grid frame.
            fprintf(stderr, "[trellis] --refine-mesh with --retopo cannot restore the input transform;"
                            " pass --refine-restore-transform off\n");
            return 1;
        }
        if (refine)
            printf("[refine] %s: V=%d F=%d, %s coords, restore transform %s\n", cfg.refine_mesh.c_str(),
                   refine_in.V(), refine_in.F(), refine_encoder ? "encoder" : "voxel", cfg.refine_restore ? "on" : "off");
    }

    // ---- [1/6] background removal, per view ----
    // BiRefNet is loaded once (lazily, on the first view that wants it) and reused. On a
    // BirefnetAllocError it is reloaded on the CPU backend (same matte, slower) and, in auto
    // mode, the threshold matte is the last resort. Model has no destructor: every exit path
    // below frees it (a leaked load used to cost the next retry its memory).
    struct ViewData { std::vector<unsigned char> cutout; int cut_sz = 0; vector<float> dino, dino1024, guide, guide1024; };
    std::vector<ViewData> vd(V);
    const bool bg_on_cpu = backend_is_htp(requested_backend);
    trellis::Model bm;
    bool bm_loaded = false, bm_cpu = false;
    struct BmGuard { trellis::Model& m; ~BmGuard() { m.free(); } } bm_guard{bm};
    auto load_bm = [&](bool on_cpu) {
        bm.free(); bm_loaded = false;
        const std::string bg_saved_backend = trellis::g_backend;
        if (on_cpu) trellis::g_backend = "CPU";
        try { bm = trellis::Model::load(M + "/birefnet.gguf", on_cpu ? -1 : gpu); }
        catch (...) { trellis::g_backend = bg_saved_backend; throw; }
        trellis::g_backend = bg_saved_backend;
        bm_loaded = true;
        bm_cpu = ggml_backend_is_cpu(bm.backend);
    };
    // Pixal3D multi-view frames the views together, so it keeps the uncropped mattes and `cutout`
    // only marks success until all of them are known.
    std::vector<trellis::Matte> raw_mattes(pix_mv ? V : 0);
    auto threshold_view = [&](int v) {
        if (!pix_mv) return trellis::threshold_cutout(views[v].image, vd[v].cut_sz);
        raw_mattes[v] = trellis::threshold_matte(views[v].image);
        return std::vector<unsigned char>(raw_mattes[v].empty() ? 0 : 1);
    };
    auto birefnet_view = [&](int v) {
        const int dev = gpu < 0 ? 0 : gpu;
        if (!pix_mv) return trellis::birefnet_cutout(views[v].image, bm, dev, vd[v].cut_sz);
        raw_mattes[v] = trellis::birefnet_image_matte(views[v].image, bm, dev);
        return std::vector<unsigned char>(raw_mattes[v].empty() ? 0 : 1);
    };
    for (int v = 0; v < V; ++v) {
        const std::string& img = views[v].image;
        std::vector<unsigned char>& cutout = vd[v].cutout;
        const std::string tag = V > 1 ? ("view " + std::to_string(v + 1) + "/" + std::to_string(V) + " ") : std::string();
        bool birefnet = cfg.birefnet == 1;
        if (cfg.birefnet < 0) {
            // Auto bg-removal. A pre-matted image keeps its own alpha (threshold path uses it
            // as-is). Otherwise prefer the neural matte: the white-threshold rule reads specular
            // highlights (min(RGB)>=232) as background, and conditioning the flow on an object
            // with punched-out highlights makes it generate HOLES right there (issue #1
            // follow-ups: helmet-crest and axe-edge highlights on assets/goblin.png).
            if (trellis::image_has_alpha(img)) {
                birefnet = false;
            } else {
                FILE* bf = fopen((M + "/birefnet.gguf").c_str(), "rb");
                if (bf) { fclose(bf); birefnet = true; }
                else printf("      (birefnet.gguf not found -- falling back to threshold matte;"
                            " bright highlights may punch holes)\n");
            }
        }
        if (birefnet) {
            printf("[1/6] preprocess %s%s (BiRefNet bg removal, %s)\n", tag.c_str(), img.c_str(), cascade ? "1024 cascade" : "512");
            // Full BiRefNet (Swin-L backbone + deformable-conv decoder) runs on the GPU. Cutout computed
            // once, normalized for 512 and 1024.
            // BiRefNet's small convolutions are slower and currently nondeterministic on HTP.
            // Keep other explicitly selected backends on their existing path.
            //
            // The matte needs ~0.45 GB of weights plus a ~0.9 GB compute buffer for the stage-0
            // window-attention graph (TRELLIS_DBG_ALLOC=1 prints every graph). On GPUs that cannot
            // spare that (issue #24: "birefnet alloc") the run used to die right here, even though
            // the flow stages that follow would have fit. So: GPU, then the same model on the CPU
            // backend (same output, slower), and in auto mode the threshold matte as a last resort.
            try {
                if (!bm_loaded) load_bm(bg_on_cpu);
                cutout = birefnet_view(v);
            } catch (const trellis::BirefnetAllocError& e) {
                printf("      %s\n", e.what());
                if (!bm_cpu) {
                    printf("      -> retrying BiRefNet on the CPU backend (same matte, slower)\n"); fflush(stdout);
                    try { load_bm(true); cutout = birefnet_view(v); }
                    catch (const std::exception& e2) { printf("      %s\n", e2.what()); }
                }
                if (cutout.empty()) {
                    if (cfg.birefnet == 1) throw;   // explicit --bg-removal birefnet: report, don't substitute
                    printf("      -> falling back to the threshold matte; bright highlights may punch holes\n"); fflush(stdout);
                    cutout = threshold_view(v);
                }
            }
            if (cutout.empty()) return 1;
        } else {
            printf("[1/6] preprocess %s%s (%s)\n", tag.c_str(), img.c_str(), cascade ? "1024 cascade" : "512");
            cutout = threshold_view(v);
            if (cutout.empty()) return 1;
        }
    }
    bm.free(); bm_loaded = false;
    if (pix_mv) {
        // One scale for every view: the cameras share an orbit, so an object that is smaller in one
        // image IS narrower from there. Cropping each view to its own box would lose that.
        const bool shared = cfg.transforms.empty() && !cfg.mv_source_framing;
        int half = 0, hmin = 0, hmax = 0;
        vector<trellis::MatteBox> box(V);
        if (shared) for (int v = 0; v < V; ++v) {
            box[v] = trellis::matte_box(raw_mattes[v]);
            half = std::max(half, box[v].half);
            if (std::fabs(views[v].el_deg) > 1.0f) continue;
            hmin = hmin ? std::min(hmin, box[v].h) : box[v].h;
            hmax = std::max(hmax, box[v].h);
        }
        if (hmin > 0 && hmax > 1.25 * hmin)
            printf("      [warn] the object is %d px tall in one level view and %d px in another: the shared framing"
                   " assumes the same camera, distance and image scale\n", hmin, hmax);
        for (int v = 0; v < V; ++v) {
            const trellis::Matte& m = raw_mattes[v];
            int x0, y0;
            if (shared) {
                vd[v].cut_sz = 2 * half;
                x0 = box[v].cx - half; y0 = box[v].cy - half;
            } else {
                // Uncropped; a non-square image is padded about its centre, which widens the FOV.
                vd[v].cut_sz = std::max(m.W, m.H);
                x0 = -(vd[v].cut_sz - m.W) / 2; y0 = -(vd[v].cut_sz - m.H) / 2;
                rig.views[v].camera_angle_x = trellis::pixal3d_padded_fov(rig.views[v].camera_angle_x, m.W, vd[v].cut_sz);
            }
            vd[v].cutout = trellis::crop_matte(m, x0, y0, vd[v].cut_sz);
            raw_mattes[v] = trellis::Matte();
        }
        cams = trellis::pixal3d_rig_cameras(rig);
        cam = cams[0];
        for (int v = 0; v < V; ++v) {
            const auto& c = rig.views[v].c2w;
            printf("      view %d: %s  camera (%+.3f, %+.3f, %+.3f), fov %.2f deg, %d px frame\n", v, views[v].image.c_str(),
                   c[3], c[7], c[11], rig.views[v].camera_angle_x * 180.0f / 3.14159265358979f, vd[v].cut_sz);
        }
    }
    // Bbox-normalised mattes for the pose checks (mv_pose.h). Taken now: the cutouts of views
    // 1.. are released once DINOv3 has encoded them.
    std::vector<trellis::Silhouette> mattes;
    if (blend_mv)
        for (int v = 0; v < V; ++v)
            mattes.push_back(trellis::matte_silhouette(vd[v].cutout.data(), vd[v].cut_sz, vd[v].cut_sz));

    // --dump-bg: write the bg-removal cutout next to the output; --bg-only: stop here.
    // View 0 keeps the historical <out>_cutout.png; view i > 0 writes <out>_cutout_v<i>.png.
    if (cfg.dump_bg || cfg.bg_only) {
        for (int v = 0; v < V; ++v) {
            const std::vector<unsigned char>& cutout = vd[v].cutout;
            const int cut_sz = vd[v].cut_sz;
            const std::string cut_png = outglb.substr(0, outglb.find_last_of('.')) +
                (v == 0 ? std::string("_cutout.png") : "_cutout_v" + std::to_string(v) + ".png");
            const int cut_channels = cut_sz > 0 && cutout.size() == (size_t)cut_sz * cut_sz * 4 ? 4 : 3;
            if (cut_sz > 0 && stbi_write_png(cut_png.c_str(), cut_sz, cut_sz, cut_channels,
                                            cutout.data(), cut_sz*cut_channels))
                printf("      bg-removal cutout -> %s\n", cut_png.c_str());
            else
                fprintf(stderr, "      [warn] could not write bg-removal cutout to %s\n", cut_png.c_str());
        }
        if (cfg.bg_only) { printf("[bg-only] done (%.1fs)\n", now() - t0); return 0; }
    }

    // Raw [0,1] guides for NAF. The DINOv3 branch wants the ImageNet-normalized tensor; NAF's
    // image encoder wants the unnormalized one, so both are kept.
    if (pix && cfg.naf)
        for (ViewData& d : vd) {
            d.guide = trellis::cutout_to_chw01(d.cutout, d.cut_sz, 512);
            if (cascade) d.guide1024 = trellis::cutout_to_chw01(d.cutout, d.cut_sz, 1024);
        }

    printf("[2/6] DINOv3 conditioning%s\n", V > 1 ? (" (" + std::to_string(V) + " views)").c_str() : "");
    // full token stream per view: 5 global + (S/16)^2 patches. The normalized pixel tensors are
    // per view and dropped as soon as that view is encoded.
    { trellis::Model m = trellis::Model::load(M + "/dinov3.gguf", gpu);
      try {
          for (int v = 0; v < V; ++v) {
              { vector<float> chw = trellis::normalize_cutout(vd[v].cutout, vd[v].cut_sz, 512);
                vd[v].dino = trellis::dinov3_encode(m, chw, 512); }
              if (cascade) {
                  vector<float> chw1024 = trellis::normalize_cutout(vd[v].cutout, vd[v].cut_sz, 1024);
                  vd[v].dino1024 = trellis::dinov3_encode(m, chw1024, 1024);
              }
              if (v > 0) std::vector<unsigned char>().swap(vd[v].cutout);
          }
      } catch (...) { m.free(); throw; }
      m.free(); }
    const vector<float>& dino = vd[0].dino;
    const vector<float>& dino1024 = vd[0].dino1024;
    // TRELLIS.2 cross-attends over every token. Pixal3D cross-attends over the 5 global tokens
    // (cls + registers) only and routes the patch grid through the projection branch instead, so
    // the cross-attention context is just a prefix of the same tensor.
    constexpr size_t N_GLOBAL_FLOAT = 5 * 1024;
    vector<float> cond    = pix ? vector<float>(dino.begin(), dino.begin() + N_GLOBAL_FLOAT) : dino;
    vector<float> cond1024;
    if (cascade)
        cond1024 = pix ? vector<float>(dino1024.begin(), dino1024.begin() + N_GLOBAL_FLOAT) : dino1024;
    if (pix_mv) {   // the global tokens are averaged over the views, like the projected features
        auto mean_globals = [&](vector<float>& c, bool hi) {
            for (int v = 1; v < V; ++v)
                for (size_t i = 0; i < c.size(); ++i) c[i] += (hi ? vd[v].dino1024 : vd[v].dino)[i];
            for (float& x : c) x /= (float)V;
        };
        mean_globals(cond, false);
        if (cascade) mean_globals(cond1024, true);
    }
    const int Lc = (int)(cond.size() / 1024);
    vector<float> neg(cond.size(), 0.0f);
    const int Lc1024 = cascade ? (int)(cond1024.size() / 1024) : 0;
    vector<float> neg1024(cond1024.size(), 0.0f);
    printf("      cond tokens=%d%s\n", Lc, cascade ? (" / 1024-cond tokens=" + std::to_string(Lc1024)).c_str() : "");
    slat_stats("cond_512 (DINOv3@512)", cond);
    if (cascade) slat_stats("cond_1024 (DINOv3@1024)", cond1024);
    // Per-stage condition sets: view 0 is `cond` above; views 1.. are their full DINOv3 streams
    // (TRELLIS.2 only: the cross-attention context IS the whole stream, and each view is blended).
    CondSet cs512{ { cond.data() }, neg.data(), Lc }, cs1024{ { cond1024.data() }, neg1024.data(), Lc1024 };
    for (int v = 1; blend_mv && v < V; ++v) {
        if ((int)(vd[v].dino.size() / 1024) != Lc || (cascade && (int)(vd[v].dino1024.size() / 1024) != Lc1024))
            throw std::runtime_error("multi-view: view " + std::to_string(v) + " has a different DINOv3 token count");
        cs512.pos.push_back(vd[v].dino.data());
        if (cascade) cs1024.pos.push_back(vd[v].dino1024.data());
    }
    // One multi-view flow run's conditioning: the stage's conds + per-token weights. `ref_res` is
    // the stage flow's own resolution, used by the ref-* presets only.
    auto make_mv = [&](const CondSet& cs, const vector<float>& w, int n_tok) {
        trellis::MultiViewCond mvc;
        for (const float* c : cs.pos) mvc.cond.push_back(trellis::FlowCond(c));
        mvc.neg = trellis::FlowCond(cs.neg);
        mvc.weights = w.data();
        mvc.n_tok = n_tok;
        return mvc;
    };
    auto log_weights = [&](const char* stage, const vector<float>& w) {
        const auto mw = trellis::mean_view_weights(w, V);
        printf("      [mv] %s mean weight per view:", stage);
        for (double x : mw) printf(" %.3f", x);
        printf("\n");
    };

    // Per-stage projection conditioning. `proj_ch` is read off the stage's own proj_linear rather
    // than guessed from a config, which also doubles as the check that a --model pixal3d run is
    // pointed at Pixal3D weights (and a --model trellis run is not).
    auto proj_ch_of = [&](const trellis::Model& m) -> int {
        ggml_tensor* w = m.try_get("blocks.0.cross_attn.proj_linear.weight");
        if (pix && !w)
            throw std::runtime_error("--model pixal3d but the checkpoint has no cross_attn.proj_linear "
                                     "(these are TRELLIS.2 weights)");
        if (!pix && w)
            throw std::runtime_error("--model trellis but the checkpoint has cross_attn.proj_linear "
                                     "(these are Pixal3D weights; pass --model pixal3d)");
        return w ? (int)w->ne[0] : 0;
    };
    // grid_res: the stage's projection grid. S / naf_out: the DINOv3 image size the stage was
    // trained on and its NAF target, both taken from the Pixal3D stage configs.
    auto build_proj = [&](int grid_res, int S, int naf_out, int proj_ch,
                          const vector<std::array<int,3>>* cds) {
        const bool want_naf = (proj_ch == 2048) && cfg.naf;
        trellis::ProjCond pc;
        trellis::Model nm;
        if (want_naf) nm = trellis::Model::load(M + "/pixal3d_naf.gguf", gpu);
        try {
            for (int v = 0; v < V; ++v) {
                const vector<float>& dn = (S == 1024) ? vd[v].dino1024 : vd[v].dino;
                const vector<float>& gd = (S == 1024) ? vd[v].guide1024 : vd[v].guide;
                trellis::pixal3d_fuse_add(pc, trellis::pixal3d_proj_cond(dn, S, grid_res, proj_ch, pix_mv ? cams[v] : cam, cds,
                                                                         want_naf ? &nm : nullptr, want_naf ? &gd : nullptr, naf_out));
            }
        } catch (...) { if (want_naf) nm.free(); throw; }
        if (want_naf) nm.free();
        trellis::pixal3d_fuse_finish(pc, V);
        printf("      proj cond: %sgrid %d^3, image %d, %d ch%s\n",
               V > 1 ? ("mean of " + std::to_string(V) + " views, ").c_str() : "", grid_res, S, proj_ch,
               proj_ch == 2048 ? (want_naf ? ", NAF upsampled" : ", NAF DISABLED") : "");
        return pc;
    };

    // Pose checks (include/mv_pose.h): compare each view's matte with the silhouettes of an
    // occupancy that does not depend on the views' angles (the front-view sparse structure, or
    // the refine mesh), then pick the yaw offset, fill in "auto" azimuths and flag suspicious
    // ones. Updates `views` / `blend` in place for the stages that follow.
    bool any_auto = false;
    for (int v = 1; v < V; ++v) any_auto = any_auto || views[v].auto_az;
    const bool pose_on = blend_mv && (cfg.yaw_auto || any_auto || cfg.check_views);
    auto pose_check = [&](const vector<std::array<int,3>>& cells, int G, const char* source) {
        const double tp = now();
        const trellis::PoseTable t = trellis::pose_table(cells, G, views, mattes, blend.front);
        std::vector<bool> known(V);
        for (int v = 0; v < V; ++v) known[v] = !views[v].auto_az;
        printf("[pose] silhouette IoU of the %s (%d cells @%d) vs each matte\n"
               "      (azimuths in the views' frame; the model's frame is az + yaw offset)\n", source, (int)cells.size(), G);
        if (cfg.yaw_auto) {
            const trellis::YawChoice yc = trellis::choose_yaw(t, views, known);
            printf("      yaw 0/90/180/270: %.3f %.3f %.3f %.3f -> yaw offset %g%s\n", yc.scores[0], yc.scores[1],
                   yc.scores[2], yc.scores[3], yc.yaw, yc.ambiguous ? " (ambiguous: another yaw is within the margin)" : "");
            blend.yaw_offset = yc.yaw;
        }
        const float yaw = blend.yaw_offset;
        std::vector<float> placed;
        for (int v = 0; v < V; ++v) if (known[v]) placed.push_back(views[v].az_deg);
        for (int v = 0; v < V; ++v) {
            const trellis::AzChoice ac = trellis::choose_azimuth(t, v, yaw, placed);
            auto alts = [&] {
                std::string a;
                for (float x : ac.alternatives) { char b[24]; snprintf(b, sizeof b, "%s%g", a.empty() ? "" : "/", x); a += b; }
                return a;
            };
            if (!known[v]) {
                views[v].az_deg = ac.az;
                placed.push_back(ac.az);
                printf("      view %d: az auto -> %g (IoU %.3f)%s%s\n", v, ac.az, ac.iou,
                       ac.alternatives.size() > 1 ? ", ambiguous between " : "", ac.alternatives.size() > 1 ? alts().c_str() : "");
                continue;
            }
            const float sup = t.at(v, views[v].az_deg + yaw);
            float best = 0; int kb = 0;
            for (size_t k = 0; k < t.iou[v].size(); ++k) if (t.iou[v][k] > best) { best = t.iou[v][k]; kb = (int)k; }
            const float best_az = std::fmod(kb * t.step - yaw + 720.0f, 360.0f);
            printf("      view %d: az %g (+ yaw %g) IoU %.3f; best fit az %g IoU %.3f\n", v, views[v].az_deg, yaw,
                   sup, best_az, best);
            if (v > 0 && best - sup > 0.08f)
                printf("      [warn] view %d (%s): its silhouette fits az %s better than the supplied %g (IoU %.3f vs"
                       " %.3f). Check the angle -- or the generated object's proportions differ from the photo's.\n",
                       v, views[v].image.c_str(), alts().c_str(), views[v].az_deg, best, sup);
        }
        for (int v = 0; v < V; ++v) {
            const auto d = trellis::view_dir_grid(views[v].az_deg, views[v].el_deg, blend);
            printf("      view %d: az %.1f el %.1f (+ yaw %g) -> grid dir (%+.3f, %+.3f, %+.3f)\n", v,
                   views[v].az_deg, views[v].el_deg, blend.yaw_offset, d[0], d[1], d[2]);
        }
        // TRELLIS_DBG_POSE=<dir>: write each matte and the occupancy silhouettes at 0/90/180/270
        // (yaw 0) as PGM images, for eyeballing the pose decisions.
        if (const char* dd = std::getenv("TRELLIS_DBG_POSE")) {
            auto pgm = [&](const std::string& f, const trellis::Silhouette& sil) {
                if (FILE* fp = fopen((std::string(dd) + "/" + f).c_str(), "wb")) {
                    fprintf(fp, "P5 %d %d 255\n", trellis::kSilSize, trellis::kSilSize);
                    for (uint8_t b : sil) fputc(b ? 255 : 0, fp);
                    fclose(fp);
                }
            };
            trellis::BlendParams b0 = blend; b0.yaw_offset = 0;
            for (int v = 0; v < V; ++v) pgm("matte_v" + std::to_string(v) + ".pgm", mattes[v]);
            for (int a = 0; a < 360; a += 90)
                pgm("occ_az" + std::to_string(a) + ".pgm", trellis::voxel_silhouette(cells, G, (float)a, 0, b0));
        }
        printf("      pose check %.2fs\n", now() - tp);
    };
    // The blend of one stage: the run's blend with that stage's temperature.
    auto stage_blend = [&](int stage) {
        trellis::BlendParams b = blend;
        b.temperature = trellis::stage_blend_temp(cfg, stage);
        return b;
    };

    vector<std::array<int,3>> coords;
    // Refine: the fine coords @R come from the input mesh; no sparse-structure or LR stage runs.
    vector<std::array<int,3>> refine_fine;
    const int refine_R = cascade ? cfg.hr_res : 512;
    trellis::ShapeLatent texmesh_lat;   // the input mesh's shape SLAT (raw posterior mean)
    trellis::DecodeTree texmesh_tree;   // the tex decoder's voxel tree: exactly the mesh's voxels
    if (texmesh) {
        printf("[3/6] voxelize + encode the input mesh @res%d (sparse-structure flow skipped)\n", refine_R);
        const double tv = now();
        trellis::DualGrid dg = trellis::mesh_to_flexible_dual_grid(refine_in.verts.data(), refine_in.V(),
                                                                   refine_in.faces.data(), refine_in.F(),
                                                                   refine_R, /*coords_only=*/false);
        std::vector<float>().swap(refine_in.verts);
        std::vector<int32_t>().swap(refine_in.faces);
        printf("      %d occupied voxels @res%d (%.1fs)\n", (int)dg.coords.size(), refine_R, now() - tv);
        if (dg.coords.empty()) { fprintf(stderr, "--texture-mesh: the mesh voxelized to nothing\n"); return 1; }
        { trellis::Model em = trellis::Model::load(M + "/shape_enc.gguf", gpu);
          try { texmesh_lat = trellis::shape_encode(em, dg); } catch (...) { em.free(); throw; }
          em.free(); }
        std::vector<float>().swap(dg.dual);
        printf("      shape SLAT encode -> %d latent voxels @res%d (%.1fs)\n", (int)texmesh_lat.coords.size(),
               texmesh_lat.grid, now() - tv);
        slat_stats("encoded mesh slat", texmesh_lat.feats);
        texmesh_tree = trellis::decode_tree_from_fine(dg.coords, texmesh_lat.coords);
        // Upstream has no token cap here. Past the cascade's cap the texture flow's attention
        // may not fit, and the run is long anyway: stop with the remedy instead.
        const int ntok = (int)texmesh_lat.coords.size();
        if (ntok > cfg.max_tokens)
            throw std::runtime_error("this mesh gives " + std::to_string(ntok) + " texture tokens at res " +
                                     std::to_string(refine_R) + ", more than --max-tokens " +
                                     std::to_string(cfg.max_tokens) + "; use --res 512");
        if (ntok > 16384 && refine_R > 512)
            printf("      [warn] %d texture tokens: the texture flow will be slow; --res 512 has ~4x fewer\n", ntok);
        if (pose_on) {
            const int G = 64, f = std::max(1, refine_R / G);
            std::set<std::array<int,3>> cs;
            for (const auto& c : dg.coords) cs.insert({c[0] / f, c[1] / f, c[2] / f});
            pose_check(vector<std::array<int,3>>(cs.begin(), cs.end()), G, "input mesh voxels");
        }
    } else if (refine) {
        printf("[3/6] voxelize the input mesh @res%d (sparse-structure flow skipped)\n", refine_R);
        const double tv = now();
        trellis::DualGrid dg = trellis::mesh_to_flexible_dual_grid(refine_in.verts.data(), refine_in.V(),
                                                                   refine_in.faces.data(), refine_in.F(),
                                                                   refine_R, /*coords_only=*/!refine_encoder);
        std::vector<float>().swap(refine_in.verts);
        std::vector<int32_t>().swap(refine_in.faces);
        printf("      %d occupied voxels @res%d (%.1fs)\n", (int)dg.coords.size(), refine_R, now() - tv);
        if (refine_encoder) {
            // The reference refiner: encode the dual grid to a shape SLAT, then let the shape
            // decoder's upsampler grow it back to fine coords @R. Only the coordinates are kept;
            // the shape SLAT itself is re-sampled from noise below.
            trellis::ShapeLatent lat;
            { trellis::Model em = trellis::Model::load(M + "/shape_enc.gguf", gpu);
              try { lat = trellis::shape_encode(em, dg); } catch (...) { em.free(); throw; }
              em.free(); }
            trellis::DualGrid().coords.swap(dg.coords);
            std::vector<float>().swap(dg.dual);
            printf("      shape SLAT encode -> %d latent voxels @res%d (%.1fs)\n", (int)lat.coords.size(), lat.grid, now() - tv);
            slat_stats("encoded mesh slat", lat.feats);
            { trellis::Model dm = trellis::Model::load(M + "/shape_dec.gguf", gpu);
              try { refine_fine = trellis::shape_upsample(dm, lat.feats, lat.coords); } catch (...) { dm.free(); throw; }
              dm.free(); }
            printf("      decoder upsample -> %d fine coords @res%d (%.1fs)\n", (int)refine_fine.size(), refine_R, now() - tv);
        } else {
            refine_fine = std::move(dg.coords);
        }
        if (refine_fine.empty()) { fprintf(stderr, "--refine-mesh: the mesh voxelized to nothing\n"); return 1; }
        if (pose_on) {
            const int G = 64, f = std::max(1, refine_R / G);
            std::set<std::array<int,3>> cs;
            for (const auto& c : refine_fine) cs.insert({c[0] / f, c[1] / f, c[2] / f});
            pose_check(vector<std::array<int,3>>(cs.begin(), cs.end()), G, "refine mesh voxels");
        }
    } else {
    printf("[3/6] sparse-structure flow + decode\n");
    {
        trellis::Model m = trellis::Model::load(M + FP + "ss_flow.gguf", gpu);
        trellis::DiTParams p; p.in_ch = 8; p.out_ch = 8; p.d_cond = 1024; p.cast_f32 = F32;
        p.proj_ch = proj_ch_of(m); p.proj_mode = p.proj_ch > 0;
        // The sparse-structure DiT is dense at 16^3, and Pixal3D's SS stage projects a 16^3 grid,
        // so its proj tokens line up one-to-one with the DiT tokens in the same x-major order.
        trellis::ProjCond pc;
        if (pix) pc = build_proj(16, 512, 0, p.proj_ch, nullptr);
        trellis::DitRunner* run = trellis::make_dense_runner(m, p, 16, Lc);
        trellis::FlowFwd fwd = [&](const vector<float>& x, float ts, const trellis::FlowCond& c){ return run->forward(x, ts, c); };
        trellis::SamplerParams sp; sp.steps=(cfg.steps>0?cfg.steps:12); sp.guidance_strength=cfg.gss; sp.guidance_rescale=0.7f; sp.gi0=0.6f; sp.gi1=1.0f; sp.rescale_t=5.0f;
        // [8,4096] latent -> 64^3 occupancy logits.
        auto decode = [&](const vector<float>& z) {
            // transpose [8,L] -> torch [8,16,16,16] memory (c*4096 + sp)
            vector<float> zdec(8*4096);
            for (int c = 0; c < 8; ++c) for (int sp2 = 0; sp2 < 4096; ++sp2) zdec[(size_t)c*4096 + sp2] = z[c + 8*sp2];
            // This small decoder currently miscomputes a CONT/view-to-ADD chain on HTP.
            // Its CPU cost is negligible; other backends retain their existing placement.
            const std::string saved_backend = trellis::g_backend;
            const bool ss_dec_on_cpu = backend_is_htp(requested_backend);
            if (ss_dec_on_cpu) trellis::g_backend = "CPU";
            trellis::Model d = trellis::Model::load(M + "/ss_dec.gguf", ss_dec_on_cpu ? -1 : gpu);
            trellis::g_backend = saved_backend;
            vector<float> lg = trellis::ss_decode(d, zdec); d.free();
            return lg;
        };
        // Multi-view runs may need two passes from the same noise: the front view alone (the
        // pose checks and --mv-ss union need an occupancy that does not depend on the views'
        // angles) and the blended one. A plain run is just one of the two.
        // --mv-ss: 0 blend, 1 union (front OR blend), 2 fill (blend plus the front pass's cells
        // on the front-view lines of sight the blend misses).
        const bool ss_mv = mv_on(1);
        const bool blended = ss_mv;
        const bool front_pass = !blended || pose_on || cfg.mv_ss != 0;
        const bool keep_front = cfg.mv_ss != 0;
        const vector<float> x0 = noise(8*4096);
        vector<float> logits, z;
        if (front_pass) {
            if (ss_mv) printf("      front-view pass%s\n", pose_on ? " (pose check)" : " (--mv-ss)");
            z = trellis::sample_flow(fwd, x0,
                    trellis::FlowCond(cond.data(), pix ? pc.proj.data()     : nullptr),
                    trellis::FlowCond(neg.data(),  nullptr), sp);  // [8,4096] ne0=8
        }
        if (blended) {
            vector<float> front_logits;
            if (front_pass) {
                front_logits = decode(z);
                if (pose_on) pose_check(trellis::occupied_cells(front_logits, 64), 64, "front-view occupancy");
                if (!keep_front) vector<float>().swap(front_logits);
            }
            const vector<float> w = trellis::view_weights_dense(16, views, stage_blend(0));
            log_weights("ss", w);
            z = trellis::sample_flow_mv(fwd, x0, make_mv(cs512, w, 4096), sp);  // [8,4096]
            delete run; run = nullptr; m.free();
            logits = decode(z);
            if (cfg.mv_ss == 2) {
                const auto fc = trellis::occupied_cells(front_logits, 64), bc = trellis::occupied_cells(logits, 64);
                const auto add = trellis::front_fill(bc, fc, 64, views[0].az_deg, views[0].el_deg, blend);
                for (size_t i : add) {
                    const auto& c = fc[i];
                    const size_t k = ((size_t)c[0] * 64 + c[1]) * 64 + c[2];
                    logits[k] = std::max(logits[k], front_logits[k]);
                }
                printf("      [mv] ss fill: blended %zu + %zu front cells on uncovered front lines of sight @64\n", bc.size(), add.size());
            } else if (keep_front) {
                size_t nf = 0, nb = 0, nu = 0;
                for (size_t i = 0; i < logits.size(); ++i) {
                    nf += front_logits[i] > 0; nb += logits[i] > 0;
                    logits[i] = std::max(logits[i], front_logits[i]);
                    nu += logits[i] > 0;
                }
                printf("      [mv] ss union: front %zu + blended %zu -> %zu cells @64\n", nf, nb, nu);
            }
        } else {
            delete run; run = nullptr; m.free();
            logits = decode(z);
            if (pose_on) pose_check(trellis::occupied_cells(logits, 64), 64, "front-view occupancy");
        }
        coords = trellis::ss_coords(logits, 64, 32);
    }
    if (cfg.voxply) { FILE*f=fopen("out/myvox.ply","wb"); fprintf(f,"ply\nformat binary_little_endian 1.0\nelement vertex %zu\nproperty float x\nproperty float y\nproperty float z\nelement face 0\nproperty list uchar int vertex_indices\nend_header\n",coords.size()); for(auto&c:coords){float p[3]={(c[0]+0.5f)/32-0.5f,(c[1]+0.5f)/32-0.5f,(c[2]+0.5f)/32-0.5f}; fwrite(p,4,3,f);} fclose(f); }
    printf("      active voxels @res32 = %d\n", (int)coords.size());
    if (coords.empty()) { fprintf(stderr, "no voxels produced\n"); return 1; }
    }   // !refine && !texmesh

    bool do_tex = cfg.texture;
    // Pixal3D publishes a single (1024) texture flow, where TRELLIS.2 publishes both. The light
    // --res 512 path has no texture model to run at all, so it degrades to geometry only.
    if (do_tex && pix && !cascade) {
        FILE* tf = fopen((M + FP + "tex_flow_512.gguf").c_str(), "rb");
        if (tf) fclose(tf);
        else { printf("      (pixal3d ships no res-512 texture flow -- writing geometry only)\n"); do_tex = false; }
    }

    // one shape SLAT flow run -> normalized [32,n] (sparse, CFG 7.5, gi[0.6,1], rescale_t 3)
    // `grid_res` is the resolution the sparse coords are expressed in — the same grid Pixal3D
    // projects for this stage — and S / naf_out are the stage's DINOv3 image size and NAF target.
    // They are ignored in TRELLIS.2 mode.
    // Multi-view: the weights live on `grid_res` (the coords' grid); the ref-* presets normalise
    // by the flow's own resolution instead (`ref_res` overrides it, for TRELLIS_MV_REF_LRBUG).
    auto shape_flow = [&](const std::string& path, const vector<std::array<int,3>>& cds,
                          const CondSet& cs, int grid_res, int S, int naf_out, int ref_res = 0) {
        const float* cnd = cs.pos[0];
        const float* ncnd = cs.neg;
        const int lc = cs.lc;
        const int n = (int)cds.size();
        trellis::Model m = trellis::Model::load(path, gpu);
        trellis::DiTParams p; p.in_ch = 32; p.out_ch = 32; p.d_cond = 1024; p.cast_f32 = F32;
        p.proj_ch = proj_ch_of(m); p.proj_mode = p.proj_ch > 0;
        trellis::ProjCond pc;
        if (pix) pc = build_proj(grid_res, S, naf_out, p.proj_ch, &cds);
        trellis::DitRunner* run = trellis::make_sparse_runner(m, p, cds, lc);
        trellis::FlowFwd fwd = [&](const vector<float>& x, float ts, const trellis::FlowCond& c){ return run->forward(x, ts, c); };
        trellis::SamplerParams sp; sp.steps=(cfg.steps>0?cfg.steps:12); sp.guidance_strength=cfg.gsh; sp.guidance_rescale=0.5f; sp.gi0=0.6f; sp.gi1=1.0f; sp.rescale_t=3.0f;
        vector<float> sn;
        if (mv_on(2)) {
            const int rr = blend.ref_norm() ? (ref_res > 0 ? ref_res : flow_model_resolution(path)) : 0;
            const vector<float> w = trellis::view_weights_sparse(cds, grid_res, views, stage_blend(1), rr);
            log_weights("shape", w);
            sn = trellis::sample_flow_mv(fwd, noise((size_t)32*n), make_mv(cs, w, n), sp);   // [32,n]
        } else {
            sn = trellis::sample_flow(fwd, noise((size_t)32*n),
                     trellis::FlowCond(cnd,  pix ? pc.proj.data()     : nullptr),
                     trellis::FlowCond(ncnd, nullptr), sp);   // [32,n]
        }
        delete run; m.free();
        return sn;
    };

    vector<float> slat_norm, slat_dn;        // normalized (for tex concat) and denormalized (for decode)
    vector<std::array<int,3>> shc;           // coords where the shape SLAT lives + is decoded
    int RES = 512;                           // final grid resolution
    const CondSet* cs_dec = &cs512;          // conds used by the HR shape + tex flows
    vector<float> lr_norm, lr_dn;            // LR (res-512) shape slat @res32 — reused for the res-512 tex path
    if (texmesh) {
        // No shape flow: the texture flow's concat input is the ENCODED shape SLAT, normalised as
        // the flow's own output would be (upstream sample_tex_slat).
        printf("[4/7] shape SLAT from the encoder (no shape flow)\n");
        shc = texmesh_lat.coords;
        const size_t n = shc.size();
        slat_norm.resize((size_t)32 * n);
        for (size_t i = 0; i < n; ++i) for (int c = 0; c < 32; ++c)
            slat_norm[(size_t)c + 32*i] = (texmesh_lat.feats[(size_t)c + 32*i] - SHAPE_MEAN[c]) / SHAPE_STD[c];
        trellis::ShapeLatent().feats.swap(texmesh_lat.feats);
        RES = refine_R; cs_dec = refine_R == 512 ? &cs512 : &cs1024;
    } else if (refine) {
        // The reference refiner: quantize the mesh's fine coords to the latent grid (with the
        // token-budget backoff) and sample the shape SLAT there from pure noise, conditioned on the
        // view(s). One stage, at the flow of the requested resolution.
        const bool r512 = refine_R == 512;
        printf("[4/7] shape SLAT flow on the mesh's coords (refine, %s)\n", r512 ? "shape_flow_512" : "shape_flow_1024");
        int hr_res = refine_R;
        shc = quantize_with_backoff(refine_fine, refine_R, refine_R, cfg.max_tokens, /*pix=*/false, hr_res);
        vector<std::array<int,3>>().swap(refine_fine);
        slat_norm = shape_flow(M + FP + (r512 ? "shape_flow_512.gguf" : "shape_flow_1024.gguf"), shc,
                               r512 ? cs512 : cs1024, /*grid_res=*/hr_res / 16, /*S=*/r512 ? 512 : 1024, /*naf_out=*/512);
        RES = hr_res; cs_dec = r512 ? &cs512 : &cs1024;
    } else if (cascade) {
        // Cascade target resolution: 1024 (default, '1024_cascade') or e.g. 1536 ('1536_cascade').
        // Both reuse the SAME shape_flow_1024 / tex_flow_1024 / cond_1024 — only the HR quantization
        // grid (res//16) and the final decode resolution change. The reference floors the backoff at
        // 1024 and caps the HR token count at max_num_tokens (49152) to stay within VRAM; the backoff
        // steps the grid down by -128 while the unique res//16 token count would exceed it.
        // Verified end-to-end: a clean reconstruction reaches grid 96 (res1536, ~15k tokens) and
        // decodes a coherent ~5.4M-vert mesh — the c26fc76 FA holds at the cascade's token counts.
        // (Caveat: a *bad TRELLIS seed* can yield a degenerate ~4x-bloated SLAT — ~44k tokens, garbage
        //  geometry, and it can NaN the HR FA at grid 80. That's a reconstruction-quality problem, not
        //  an FA limit: re-roll the seed rather than lowering this cap.)
        const int hr_target = cfg.hr_res;
        const int max_tok   = cfg.max_tokens;
        printf("[4/7] shape SLAT flow (LR 512 -> upsample -> HR %d cascade, max_tok=%d)\n", hr_target, max_tok);
        // (1) LR shape flow @res32 with cond_512
        // TRELLIS_MV_REF_LRBUG=1 (ref-* presets only) reproduces the reference cascade, which builds
        // its LR multi-view sampler with the HR flow's resolution.
        const bool lr_bug = std::getenv("TRELLIS_MV_REF_LRBUG") && blend.ref_norm() && mv_on(2);
        lr_norm = shape_flow(M + FP + "shape_flow_512.gguf", coords, cs512,
                             /*grid_res=*/32, /*S=*/512, /*naf_out=*/512,
                             lr_bug ? flow_model_resolution(M + FP + "shape_flow_1024.gguf") : 0);
        lr_dn.resize(lr_norm.size());
        for (size_t n = 0; n < coords.size(); ++n) for (int c = 0; c < 32; ++c)
            lr_dn[(size_t)c + 32*n] = lr_norm[(size_t)c + 32*n]*SHAPE_STD[c] + SHAPE_MEAN[c];
        slat_stats("LR slat (res32, decodes OK via upsample)", lr_dn);
        // (2) decoder.upsample(LR slat, 4) -> res512 coords
        vector<std::array<int,3>> hr_coords;
        { trellis::Model m = trellis::Model::load(M + "/shape_dec.gguf", gpu);
          hr_coords = trellis::shape_upsample(m, lr_dn, coords); m.free(); }
        // (3) quantize res512 -> res(hr_res//16) with the reference's adaptive token-budget backoff:
        //     start at hr_target, step -128 toward the 1024 floor while the unique token count
        //     would exceed max_num_tokens. grid = hr_res//16 is integral since 128/16 = 8
        //     (1536->96, 1408->88, ..., 1024->64). See quantize_with_backoff for why the two
        //     families quantize differently.
        int hr_res = hr_target;
        shc = quantize_with_backoff(hr_coords, 512, hr_target, max_tok, pix, hr_res);
        // (4) HR shape flow @res(hr_res//16) with cond_1024. The projection grid follows the same
        //     backoff as the token grid — Pixal3D overrides its cond model's grid_resolution to
        //     hr_res//16 for exactly this reason — while the NAF target stays at the stage's 512.
        // The HR stage is the only one conditioned on DINOv3 at 1024. If its feature map were read
        // with a different spatial layout than the 512 one — which the LR stage uses successfully —
        // nothing else in the pipeline would show it: the features would still be well-scaled,
        // well-correlated across the proj halves, and finite.
        if (pix)
            printf("      [stats] proj: DINOv3@1024 vs @512 agreement on the same points = %.3f\n",
                   trellis::pixal3d_cross_res_agreement(dino1024, 1024, dino, 512,
                                                        hr_res / 16, cam, shc));
        slat_norm = shape_flow(M + FP + "shape_flow_1024.gguf", shc, cs1024,
                               /*grid_res=*/hr_res / 16, /*S=*/1024, /*naf_out=*/512);
        RES = hr_res; cs_dec = &cs1024;
    } else {
        printf("[4/7] shape SLAT flow (512)\n");
        shc = coords;
        slat_norm = shape_flow(M + FP + "shape_flow_512.gguf", coords, cs512,
                               /*grid_res=*/32, /*S=*/512, /*naf_out=*/512);
    }
    const int N = (int)shc.size();
    slat_dn.resize(slat_norm.size());
    for (int n = 0; n < N; ++n) for (int c = 0; c < 32; ++c)
        slat_dn[(size_t)c + 32*n] = slat_norm[(size_t)c + 32*n]*SHAPE_STD[c] + SHAPE_MEAN[c];
    slat_stats(cascade ? "HR slat" : "slat (res32)", slat_dn);
    if (cascade && cfg.dump_slat) {   // dump HR slat for the reference-decoder diff
        FILE* f = fopen("/tmp/hr_slat.bin", "wb");
        if (f) {
            int n = N, res = RES; fwrite(&n, 4, 1, f); fwrite(&res, 4, 1, f);
            for (auto& c : shc) { int xyz[3] = { c[0], c[1], c[2] }; fwrite(xyz, 4, 3, f); }
            fwrite(slat_dn.data(), 4, slat_dn.size(), f); fclose(f);
            printf("      [dump] /tmp/hr_slat.bin: N=%d res=%d feats=%zu\n", n, res, slat_dn.size());
        }
    }

    trellis::Mesh mesh;
    trellis::ShapeOut so;
    if (texmesh) {
        printf("[5/7] no shape decode: the input mesh (V=%d F=%d), %d voxels @res%d from the encoder\n",
               texmesh_in.V(), texmesh_in.F(), (int)texmesh_tree.coords.size(), RES);
        mesh = texmesh_in;
        so.res = RES;
        so.coords = std::move(texmesh_tree.coords);
        so.subs = std::move(texmesh_tree.subs);
    } else {
    printf("[5/7] FlexiDualGrid shape decode -> mesh @res%d\n", RES);
    {
        trellis::Model m = trellis::Model::load(M + "/shape_dec.gguf", gpu);
        so = trellis::shape_decode(m, slat_dn, shc, RES); m.free();
        printf("      decoded voxels @res%d = %d\n", so.res, (int)so.coords.size());
        mesh = trellis::dual_grid_to_mesh(so);
        // feats7 is consumed by dual_grid_to_mesh and is never referenced again.
        // Release it before the enormous host-side topology passes; on the
        // 31M-voxel torture case this returns ~830 MiB immediately.
        const size_t shape_feat_bytes = so.feats7.capacity() * sizeof(float);
        std::vector<float>().swap(so.feats7);
        if (shape_feat_bytes >= (size_t)128 * 1024 * 1024) {
            printf("      [host-mem] released shape feats7 %.2f GiB before mesh postprocess\n",
                   shape_feat_bytes / (1024.0*1024.0*1024.0));
            fflush(stdout);
        }
    }
    printf("      mesh V=%d F=%d\n", mesh.V(), mesh.F());
    {   // reference postprocess fills small holes BEFORE the remesh (max_hole_perimeter=3e-2):
        // open cracks make the narrow-band in/out test ambiguous and leak holes into the
        // remeshed surface (ours had ~30x the reference's boundary edges without this).
        const int nh = trellis::fill_holes(mesh.verts, mesh.faces, 3e-2f);
        if (nh) printf("      filled %d small holes -> V=%d F=%d\n", nh, mesh.V(), mesh.F());
    }
    if (const char* dp = std::getenv("TRELLIS_DUMP_DECMESH")) {   // pre-remesh decoded mesh (int V,F,verts,faces) for remesh A/B
        FILE* f = fopen(dp, "wb"); if (f) { int v=mesh.V(), fc=mesh.F();
            fwrite(&v,4,1,f); fwrite(&fc,4,1,f); fwrite(mesh.verts.data(),4,mesh.verts.size(),f); fwrite(mesh.faces.data(),4,mesh.faces.size(),f); fclose(f);
            printf("      [dump] pre-remesh mesh -> %s\n", dp); fflush(stdout); }
    }
    }   // !texmesh

    vector<float> colors, pbr6, dual_pbr6;   // colors = base RGB (PLY); pbr6 = per-vertex [V*6] for UV bake
    const std::string retopo_dual_post=(retopo_run/"dual-high.post").string();
    const char* dual_pbr_path=cfg.retopo_dual_pbr ? retopo_dual_post.c_str() : std::getenv("TRELLIS_DUMP_DUAL_PBR_POST");
    trellis::ShapeOut so_tex;                                    // res-512 tex-guide decode (mixed-res path)
    const vector<std::array<int,3>>* pbr_coords = &so.coords;    // coords/res the bake samples the PBR at
    int pbr_res = so.res;
    if (do_tex) {
        // Texture PBR resolution. A dense res-1024 decode paints its outermost voxel layer with a
        // partial-coverage "skin" (dark/incoherent), and the bake, snapping the decimated mesh through
        // that layer, samples it inconsistently -> salt-and-pepper / colour-patch speckle. (Verified on
        // the reference decoder: it produces the same skin at res-1024.) The res-512 decode never
        // resolves that layer, so its clean, coherent PBR baked onto the res-1024 mesh keeps the
        // geometry detail without the speckle. Auto: drop to 512 above ~9M voxels; --tex-res forces it.
        constexpr int DENSE_TEX = 9000000;
        const int tex_res = cfg.tex_res > 0 ? cfg.tex_res
                          : (cascade && (int)so.coords.size() > DENSE_TEX ? 512 : RES);
        // Pixal3D does not publish a res-512 texture flow; its texture stays at cascade resolution.
        // Refine has no LR SLAT to drive the res-512 texture path: always texture at RES.
        const bool mixed = cascade && tex_res != RES && !pix && !refine && !texmesh;
        if ((refine || texmesh) && (cfg.tex_res > 0 && cfg.tex_res != RES))
            printf("      (--tex-res %d is not supported with %s; texturing at res %d)\n", cfg.tex_res,
                   texmesh ? "--texture-mesh" : "--refine-mesh", RES);
        else if ((refine || texmesh) && cascade && (int)so.coords.size() > DENSE_TEX)
            printf("      (dense decode, %d voxels: texturing at res %d -- expect some outer-skin speckle)\n",
                   (int)so.coords.size(), RES);
        if (dual_pbr_path && (!*dual_pbr_path || !mixed || RES != 1024)) {
            fprintf(stderr, "[trellis] dual PBR requires TRELLIS.2 with 1024 geometry and 512 primary PBR\n");
            return 1;
        }
        printf("[6/7] texture SLAT flow + PBR decode%s\n", mixed ? "  (res-512 texture on res-1024 mesh)" : "");

        if (mixed) {   // decode a res-512 shape (from the LR slat) to guide the res-512 tex decode
            trellis::Model m = trellis::Model::load(M + "/shape_dec.gguf", gpu);
            so_tex = trellis::shape_decode(m, lr_dn, coords, 512); m.free();
            pbr_coords = &so_tex.coords; pbr_res = so_tex.res;
            // The texture decoder needs only coords+subdivision masks from this
            // guide; its 7-channel shape features are dead weight from here on.
            std::vector<float>().swap(so_tex.feats7);
            // Mixed mode now samples PBR from so_tex.coords, so the giant HR
            // coordinate table can also be returned to the OS before tex flow.
            if (!dual_pbr_path) std::vector<std::array<int,3>>().swap(so.coords);
            printf("      res-512 tex-guide decode: %d voxels\n", (int)so_tex.coords.size());
            printf("      [host-mem] mixed texture: %s + tex-guide feats7\n",
                   dual_pbr_path ? "retained HR shape coords for dual PBR" : "released HR shape coords");
            fflush(stdout);
        }
        auto decode_texture = [&](bool use_mixed) {
            const std::string tflow = M + FP + (use_mixed ? "tex_flow_512.gguf" : (cascade ? "tex_flow_1024.gguf" : "tex_flow_512.gguf"));
            const vector<std::array<int,3>>& tcoords = use_mixed ? coords : shc;
            const vector<float>& tslat = use_mixed ? lr_norm : slat_norm;
            const CondSet& tcs = use_mixed ? cs512 : *cs_dec;
            const float* tcond = tcs.pos[0];
            const float* tneg = tcs.neg;
            const int tlc = tcs.lc;
            const int tN = (int)tcoords.size();
            const auto& tsubs = use_mixed ? so_tex.subs : so.subs;
            const int Mv = (int)(use_mixed ? so_tex.coords.size() : so.coords.size());
            const bool tex_lr = use_mixed || !cascade;
            const int tgrid = tex_lr ? 32 : RES / 16;
            const int tS = tex_lr ? 512 : 1024;
            const int tnaf = tex_lr ? 256 : 1024;
            vector<float> texlat;

            trellis::Model m = trellis::Model::load(tflow, gpu);
            trellis::DiTParams p; p.in_ch = 64; p.out_ch = 32; p.d_cond = 1024; p.cast_f32 = F32;
            p.proj_ch = proj_ch_of(m); p.proj_mode = p.proj_ch > 0;
            trellis::ProjCond pc;
            if (pix) pc = build_proj(tgrid, tS, tnaf, p.proj_ch, &tcoords);
            trellis::DitRunner* run = trellis::make_sparse_runner(m, p, tcoords, tlc);
            trellis::FlowFwd fwd = [&](const vector<float>& st, float ts, const trellis::FlowCond& c) {
                vector<float> x64((size_t)64 * tN);
                for (int n = 0; n < tN; ++n) {
                    for (int k = 0; k < 32; ++k) x64[(size_t)k + 64*n]      = st[(size_t)k + 32*n];
                    for (int k = 0; k < 32; ++k) x64[(size_t)32 + k + 64*n] = tslat[(size_t)k + 32*n];
                }
                return run->forward(x64, ts, c);
            };
            trellis::SamplerParams sp; sp.steps=(cfg.steps>0?cfg.steps:12); sp.guidance_strength=1.0f; sp.guidance_rescale=0.0f; sp.gi0=0.6f; sp.gi1=0.9f; sp.rescale_t=3.0f;
            if (mv_on(4)) {
                const int rr = blend.ref_norm() ? flow_model_resolution(tflow) : 0;
                vector<float> w = trellis::view_weights_sparse(tcoords, tgrid, views, stage_blend(2), rr);
                if (cfg.mv_visibility) {
                    const auto mv = trellis::apply_visibility(w, tcoords, tgrid, views, stage_blend(2));
                    printf("      [mv] tex visibility (mean per view):");
                    for (double x : mv) printf(" %.3f", x);
                    printf("\n");
                }
                log_weights("tex", w);
                texlat = trellis::sample_flow_mv(fwd, noise((size_t)32*tN), make_mv(tcs, w, tN), sp);  // [32,tN]
            } else {
                texlat = trellis::sample_flow(fwd, noise((size_t)32*tN),
                             trellis::FlowCond(tcond, pix ? pc.proj.data()     : nullptr),
                             trellis::FlowCond(tneg,  nullptr), sp);  // [32,tN]
            }
            delete run; m.free();
            for (int n = 0; n < tN; ++n) for (int c = 0; c < 32; ++c) texlat[(size_t)c + 32*n] = texlat[(size_t)c + 32*n]*TEX_STD[c] + TEX_MEAN[c];
            trellis::Model decoder = trellis::Model::load(M + "/tex_dec.gguf", gpu);
            vector<float> pbr = trellis::tex_decode(decoder, texlat, tcoords, tsubs); decoder.free();
            vector<float> decoded((size_t)Mv * 6);
            auto cl = [](float v){ return v < 0 ? 0.f : (v > 1 ? 1.f : v); };
            for (int i = 0; i < Mv; ++i)
                for (int k = 0; k < 6; ++k)
                    decoded[(size_t)i*6 + k] = cl(pbr[(size_t)k + 6*i] * 0.5f + 0.5f);
            return decoded;
        };
        const auto texture_rng = rng;
        pbr6 = decode_texture(mixed);
        const int Mv = (int)pbr_coords->size();
        colors.resize((size_t)Mv * 3);
        for (int i = 0; i < Mv; ++i)
            for (int k = 0; k < 3; ++k)
                colors[(size_t)i*3 + k] = pbr6[(size_t)i*6 + k];
        printf("      PBR voxels=%d @res%d\n", Mv, pbr_res);
        if (dual_pbr_path) {
            rng = texture_rng;
            dual_pbr6 = decode_texture(false);
            printf("      secondary PBR voxels=%zu @res%d\n", dual_pbr6.size()/6, so.res);
        }
        // Texture decode has consumed the subdivision guides.  Release their
        // backing storage before the raw 100M+ face mesh enters weld/hole/BVH.
        std::vector<std::vector<uint8_t>>().swap(so.subs);
        std::vector<std::vector<uint8_t>>().swap(so_tex.subs);
        // `colors` is per-VOXEL but consumed per-VERTEX (weld, vertex-color GLB, PLY),
        // relying on dual_grid_to_mesh's vertex==voxel correspondence. fill_holes adds
        // cap vertices beyond Mv -- pad them (neutral grey; the caps are sub-voxel and
        // the real texture comes from the voxel-volume bake, not these colors). In
        // mixed-res mode the correspondence never held at all (res-512 voxels vs
        // res-1024 vertices): drop the colors instead of reading out of bounds.
        // (Windows surfaced this as a silent crash at [7/7]; Linux read garbage.)
        if (texmesh) colors.clear();   // per voxel, and the input's vertices are not voxels
        if (colors.size() != (size_t)mesh.V() * 3) {
            if (pbr_res == so.res && colors.size() < (size_t)mesh.V() * 3)
                colors.resize((size_t)mesh.V() * 3, 0.5f);
            else
                colors.clear();
        }
    }

    InputFrame frame;
    if ((refine && cfg.refine_restore) || texmesh) {
        frame.restore = &refine_norm;
        frame.orient_undo = orient_undo;
    }
    frame.keep_triangles = texmesh;
    frame.keep_size_mm = texmesh_size;
    return export_textured_mesh(mesh, so.res, *pbr_coords, pbr6, pbr_res,
                                dual_pbr6.empty() ? nullptr : &so.coords,
                                dual_pbr6.empty() ? nullptr : &dual_pbr6,
                                so.res, dual_pbr_path, colors, cfg, pix, frame,
                                retopo_driver, retopo_run, run_seed, t0,
                                /*allow_untextured_fallback=*/true);
}

// Low-memory GGUF projection path. Quantized rows stay in their original file.
// Only unsupported Vulkan codecs expand to FP32, one bounded tile at a time.
#include "vk.hpp"
#include "flash_exact.hpp"
#include "flash_repack.hpp"
#include "flash_topk.hpp"
#include <ggml.h>
#include <algorithm>
#include <cstring>
#include <chrono>
#include <cstdlib>
#include <unordered_map>
#include <memory>
#include <array>
#include <numeric>

namespace {
struct Args { uint64_t weights, input, output; uint32_t cols, rows; };
struct ExpertArgs { Args projection; uint64_t grid; };
struct Job { uint64_t weights, input, output; };
static_assert(sizeof(Job)==flash_exact::jobBytes);
struct JobsArgs { uint64_t jobs, grid; uint32_t cols, rows; };
struct ActivationArgs { uint64_t gate, up; uint32_t n; };
struct ExpertBank {
    vk::Buffer buffer;
    std::vector<int> expert;
    std::vector<uint64_t> age;
    uint64_t clock = 0;
};
constexpr size_t tile_bytes = 16u << 20;
struct DecodeOp { uint64_t op, groups, arg[12]; };
// All device addresses in a plan have the lifetime of its Runner. The
// indirect counts and per-request positions are data, never baked into code.
struct Plan {
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    std::vector<DecodeOp> ops;
    uint64_t age = 0;
    uint32_t batch = 0;
    bool tiled = false, valid = false;
    uint32_t shortRoutes = 0, exactRoutes = 0;
};
struct Runner {
    std::array<Plan, 32> plans{};
    uint64_t calls = 0, hits = 0;
    uint64_t shortRoutes = 0, exactRoutes = 0;
    bool cache_plans = [] {
        const auto v = std::getenv("SHIFTER_FN_REPLAY");
        return v && std::strcmp(v, "1") == 0;
    }();

    // batch 0 denotes the decode ABI. Ignore just the length hint of
    // op 15: both small-tile split kernels use a fixed dispatch size.
    bool begin_plan(const DecodeOp *ops, size_t count, uint32_t batch, bool trace, Plan *&record) {
        if (!cache_plans || trace || batch > 8 || count < 8 || count > 8192) {
            gpu.begin();
            return true;
        }
        ++calls;
        Plan *victim = &plans.front();
        for (auto &p : plans) {
            if (p.age < victim->age) victim = &p;
            if (!p.valid || p.batch != batch || p.tiled != use_tiled || p.ops.size() != count) continue;
            size_t i = 0;
            for (; i < count; ++i) {
                const auto &a = p.ops[i], &b = ops[i];
                if (a.op != b.op || (a.op != 15 && a.groups != b.groups) ||
                    std::memcmp(a.arg, b.arg, sizeof(a.arg))) break;
            }
            if (i != count) continue;
            p.age = calls;
            gpu.replay_wait(p.cmd);
            shortRoutes += p.shortRoutes;
            exactRoutes += p.exactRoutes;
            ++hits;
            return false;
        }
        victim->valid = false;
        victim->shortRoutes = victim->exactRoutes = 0;
        victim->ops.assign(ops, ops+count);
        victim->age = calls;
        victim->batch = batch;
        victim->tiled = use_tiled;
        gpu.begin_reusable(victim->cmd);
        record = victim;
        return true;
    }
    void invalidate_plans() {
        for (auto &p : plans) p.valid = false;
    }

    vk::Gpu gpu;
    // Prompt plans address resident weights directly. The synchronous
    // streaming path owns w only outside fn_prompt and keeps its 16 MiB tiles.
    static constexpr uint32_t packCols=2560, maxPackBatch=4096;
    static constexpr size_t packBytes=2u*packCols*maxPackBatch;
    vk::Buffer projection_tile() {
        const auto enabled=std::getenv("SHIFTER_FN_PACK_X");
        if (enabled && std::strcmp(enabled,"1")==0 && gpu.info().cooperativeMatrix) {
            try { return gpu.alloc_host(packBytes,"projection tile / half activations"); }
            catch (const vk::Error &) { /* Keep the original projection path. */ }
        }
        return gpu.alloc_host(tile_bytes,"projection tile");
    }
    vk::Buffer w = projection_tile();
    vk::Buffer x = gpu.alloc_host(4u << 20, "activations");
    vk::Buffer y = gpu.alloc_host(12u << 20, "outputs");
    vk::Buffer grids = gpu.alloc_host((256+1024+256+256)*8, "IQ codebooks");
    struct CachedTile { uint64_t address; size_t bytes; };
    std::unordered_map<const char *,CachedTile> resident;
    std::vector<vk::Buffer> slabs;
    size_t cursor = 0;
    static constexpr size_t slab_bytes = 64u << 20;
    static constexpr size_t max_slabs = 192;
    uint64_t retain(const char *src, size_t bytes, bool &copied) {
        auto it = resident.find(src);
        if (it != resident.end()) return it->second.bytes >= bytes ? it->second.address : 0;
        if (bytes > slab_bytes) return 0;
        if (slabs.empty() || cursor + bytes > slab_bytes) {
            if (slabs.size() >= max_slabs) return 0;
            try { slabs.push_back(gpu.alloc_host(slab_bytes,"dense GGUF cache")); }
            catch (const vk::Error &) { return 0; }
            cursor = 0;
        }
        auto &slab = slabs.back();
        uint64_t address = slab.address + cursor;
        memcpy(static_cast<char *>(slab.map)+cursor,src,bytes);
        copied = true;
        cursor += (bytes+15) & ~size_t(15);
        resident.emplace(src,CachedTile{address,bytes});
        return address;
    }
    std::unordered_map<const char *,ExpertBank> banks;
    vk::Buffer activation = gpu.alloc_host(8u << 20,"routed gate and up");
    vk::Buffer descriptors = gpu.alloc_host(128u<<10,"routed jobs");
    std::unordered_map<int,vk::Pipeline> job_pipelines, tiled, tile64, coop, moe, moeTail;
    // The first five slots retain the 8/4/2/1/3 layout used by ordinary
    // routes. The optional exact-width path also needs widths 5/6/7.
    std::unordered_map<int,std::array<vk::Pipeline,8>> routed;
    vk::Pipeline exactPack;
    std::unordered_map<int,vk::Pipeline> moePacked, moePackedTail;
    std::unordered_map<int,vk::Pipeline> moeTiny, moePackedTiny;
    bool nonzeroIQ=true;
    vk::Pipeline pack, shortPack, mmgroup, tinyGroup, gdn, gdnLDS, one6, four6;
    bool can_group(int type, uint32_t cols) const {
        // The narrow down kernel has fixed 640-column GGUF row strides.
        bool down = type==6 || type==20 || type==42;
        return cols==(down ? 640 : 2560) && routed.count(type);
    }
    vk::Pipeline &expert(int type, uint32_t cols, unsigned group=3) {
        return can_group(type,cols) ? routed.at(type)[group] : job_pipelines.at(type);
    }
    std::array<vk::Pipeline,2> attention;
    std::array<vk::Pipeline,2> qsa;
    vk::Pipeline select, index, index_mm, router, batchRouter;
    std::array<vk::Pipeline,2> split;
    vk::Pipeline split_wide, split_short;
    vk::Pipeline strip[2], dualAttention;
    vk::Pipeline triple[2][9];
    std::array<vk::Pipeline,2> packed, hc_up;
    std::array<std::array<vk::Pipeline,2>,7> hc_up_batch;
    bool fuse_hc_batch = [] {
        const auto v = std::getenv("SHIFTER_FN_HC_BATCH");
        return v && std::strcmp(v, "1") == 0;
    }();
    // Batches 4 and 8 already have dedicated ordinary GGUF kernels.
    // Other short widths use resident matrices to avoid scalar tail passes.
    std::array<vk::Pipeline,9> short_fp, short_packed[2], short_rows[2];
    struct Matrix { uint64_t address; uint32_t type,cols,rows; };
    std::unordered_map<uint64_t,Matrix> repacked;
    size_t pack_cursor=slab_bytes, pack_count=0, pack_slab=0;
    uint64_t lookup(int type, uint64_t weights, uint32_t k, uint32_t n) const {
        if (repacked.empty() || (type!=8 && type!=14)) return 0;
        auto found=repacked.find(weights);
        if (found==repacked.end()) return 0;
        auto &m=found->second;
        return m.type==uint32_t(type) && m.cols==k && m.rows==n ? m.address : 0;
    }
    std::vector<vk::Pipeline> prompt;
    vk::Buffer packed_jobs=gpu.alloc_host(12u<<20,"packed routing descriptors");
    bool use_tiled=true;
    std::unordered_map<int,vk::Pipeline> verify, verify8;
    std::unordered_map<int,vk::Pipeline> prefill, wide;
    struct Gemm { Args projection; uint32_t batch, padding; };
    std::unordered_map<int,vk::Pipeline> gemm;
    struct PackX { uint64_t input, packed; uint32_t groups, padding; };
    static_assert(sizeof(PackX)==24);
    vk::Pipeline packX, packedGemm[2];

    // A group of independent projections before the next plan barrier can
    // share one read-only X (e.g. GDN QKV and gate). If the input changes,
    // use the ordinary kernel rather than overwrite live scratch.
    bool packed_prompt(int type, Args args, uint32_t batch, uint64_t &source) {
        if (!packX.pipeline || !use_tiled || batch<128 || batch>maxPackBatch ||
            args.cols!=packCols || args.rows<6144 || args.rows%64 ||
            (type!=GGML_TYPE_Q8_0 && type!=GGML_TYPE_Q6_K) ||
            !args.input || (source && source!=args.input)) return false;
        if (!source) {
            source=args.input;
            const uint32_t groups=batch*packCols/8;
            gpu.dispatch(packX,PackX{source,w.address,groups,0},(groups+127)/128);
            gpu.barrier();
        }
        args.input=w.address;
        gpu.dispatch(packedGemm[type==GGML_TYPE_Q6_K],Gemm{args,batch,0},
                     (args.rows+127)/128,(batch+127)/128);
        return true;
    }
    // The row-pair kernel shares each 512-column activation slice in LDS.
    // Keep the original paths for unpacked weights and partial chunks.
    bool packedVerify = [] {
        const auto v = std::getenv("SHIFTER_FN_PACKED_VERIFY");
        return v && std::strcmp(v,"1")==0;
    }();
    vk::Pipeline commitVerify, q6Full, q8Full;
    uint32_t verifyWaves=4;
    uint32_t verify_threads(uint32_t type,uint32_t batch,uint32_t rows) const {
        // Eight waves reuse the same activation tile. Keep the two- and
        // three-row variants independent: the larger register footprint can lose at high T.
        if (batch==1) return 128;
        if (verifyWaves) return 32u*verifyWaves;
        return rows==2 && (type==GGML_TYPE_Q8_0 || batch>=7) ? 256u : 128u;
    }
    vk::Pipeline verify_kernel(const std::filesystem::path &root,uint32_t type,uint32_t batch,uint32_t rows) {
        std::vector<uint32_t> spec{type,batch};
        uint32_t threads=verify_threads(type,batch,rows);
        if(rows!=2 || threads!=128) spec.push_back(rows);
        // Keep the 128-thread kernel on the original constant-stride path.
        return gpu.pipeline(root/(threads==128 ? "verify.spv" : "verify-wide.spv"),sizeof(Args),spec);
    }
    struct HeadPush {
        uint64_t table, input, output, control, indirect;
        uint32_t cols, vocab, rows, batch;
    };
    static_assert(sizeof(HeadPush)==56);
    vk::Pipeline proof, selectWidth, partialMax, finalMax;
    std::array<vk::Pipeline,9> tails[2];
    vk::Buffer headCommands;
    void finish_head(const uint64_t *a, uint32_t batch) {
        if (!proof.pipeline || batch<2 || batch>8 || !a[0] || !a[1] || !a[2] || !a[3] ||
            !a[4] || a[4]%512 || !a[6] || a[6]>16384 || a[5]<=a[6] || (a[7]!=8 && a[7]!=14))
            throw vk::Error("invalid GPU head plan");
        HeadPush h{a[0],a[1],a[2],a[3],headCommands.address,
                   uint32_t(a[4]),uint32_t(a[5]),uint32_t(a[6]),batch};
        gpu.barrier();
        gpu.dispatch(proof,h,8,batch-1);
        gpu.barrier();
        gpu.dispatch(selectWidth,h,1);
        gpu.barrier(); // Includes DRAW_INDIRECT and INDIRECT_COMMAND_READ.
        for (uint32_t t=1;t<=batch;++t)
            gpu.dispatch_indirect(tails[a[7]==14][t],h,headCommands,12*(t-1));
        gpu.barrier();
        gpu.dispatch(partialMax,h,(h.rows+127)/128,batch);
        gpu.barrier();
        gpu.dispatch(finalMax,h,1,batch);
    }
    void dense(vk::Pipeline &pipe, int type, const Args &args, uint32_t batch) {
        if (packedVerify && batch>=1 && batch<=8 && args.cols%512==0) {
            if(auto addr=lookup(type,args.weights,args.cols,args.rows)) {
                Args copy=args;
                copy.weights=addr;
                // The 2560-wide projection can amortize each LDS activation
                // over twelve rows at larger verifier widths.
                const bool six=type==GGML_TYPE_Q6_K;
                auto &full=six ? q6Full : q8Full;
                if (full.pipeline && batch==1 && args.cols==2560)
                    gpu.dispatch(full,copy,(args.rows+7)/8);
                else {
                    const bool three=args.cols==2560 && batch>=(six?5u:4u);
                    const uint32_t rowTile=three ? 3u : 2u;
                    const uint32_t rows=(verify_threads(type,batch,rowTile)/32)*rowTile;
                    auto &kernel=three ? triple[six][batch] : short_rows[six][batch];
                    gpu.dispatch(kernel,copy,(args.rows+rows-1)/rows);
                }
                return;
            }
        }
        if (batch==1) {
            if (auto addr=lookup(type,args.weights,args.cols,args.rows)) {
                Args copy=args;
                copy.weights=addr;
                gpu.dispatch(packed[type==14],copy,(args.rows+3)/4);
                return;
            }
        }
        if (batch>=2 && batch<8 && batch!=4) {
            if (type==GGML_TYPE_F32 && args.cols%8==0) {
                gpu.dispatch(short_fp[batch],args,(args.rows+3)/4);
                return;
            }
            if (auto addr=lookup(type,args.weights,args.cols,args.rows)) {
                Args copy=args;
                copy.weights=addr;
                auto i=type==GGML_TYPE_Q6_K;
                if(batch>=5 && args.cols%512==0)
                    gpu.dispatch(short_rows[i][batch],copy,(args.rows+7)/8);
                else
                    gpu.dispatch(short_packed[i][batch],copy,(args.rows+3)/4);
                return;
            }
        }
        if(use_tiled && batch>=128 && args.rows%64==0 && args.cols%32==0 && coop.count(type)) {
            gpu.dispatch(coop.at(type),Gemm{args,batch,0},(args.rows+127)/128,(batch+127)/128);
            return;
        }
        auto mm = gemm.find(type);
        if(use_tiled && batch>=128 && args.rows%64==0 && args.cols%32==0 && mm!=gemm.end()) {
            gpu.dispatch(mm->second,Gemm{args,batch,0},args.rows/64,(batch+63)/64);
            return;
        }
        if(use_tiled && batch>=64 && args.rows%4==0 && args.rows>=48 && args.cols%32==0 && tile64.count(type)) {
            gpu.dispatch(tile64.at(type),Gemm{args,batch,0},(args.rows+63)/64,(batch+63)/64);
            return;
        }
        auto tile=tiled.find(type);
        if (use_tiled && batch>=16 && args.rows>=256 && args.cols%32==0 && tile!=tiled.end()) {
            gpu.dispatch(tile->second,Gemm{args,batch,0},(args.rows+63)/64,(batch+31)/32);
            return;
        }
        if(batch==1 && type==GGML_TYPE_Q6_K && !verify.empty()) {
            gpu.dispatch(one6,args,(args.rows+3)/4);
            return;
        }
        if(batch==4 && type==GGML_TYPE_Q6_K && !verify.empty()) {
            gpu.dispatch(four6,args,(args.rows+7)/8);
            return;
        }
        if(batch==8 && verify8.count(type)) {
            gpu.dispatch(verify8.at(type),args,(args.rows+3)/4);
            return;
        }
        auto vt=verify.find(type);
        if(batch%4==0 && vt!=verify.end() && batch<=12) {
            gpu.dispatch(vt->second,args,(args.rows+3)/4,batch/4);
            return;
        }
        auto four = prefill.find(type);
        auto eight = wide.find(type);
        // A short tail must not force single-token dispatches for the
        // entire prompt. Each launch writes a disjoint range of output rows.
        uint32_t width = eight!=wide.end() && batch>=8 && batch%8<4 ? 8 : 4;
        auto *packed = width==8 ? &eight->second : (four!=prefill.end() ? &four->second : nullptr);
        uint32_t prefix = packed ? batch/width*width : 0;
        if (prefix)
            gpu.dispatch(*packed,args,(args.rows+3)/4,prefix/width);
        if (prefix<batch) {
            Args tail=args;
            tail.input+=size_t(prefix)*args.cols*4;
            tail.output+=size_t(prefix)*args.rows*4;
            gpu.dispatch(pipe,tail,(args.rows+3)/4,batch-prefix);
        }
    }
    std::vector<vk::Pipeline> decode;
    std::vector<vk::Buffer> arena;
    std::unordered_map<const char *,uint64_t> experts;
    vk::Pipeline swiglu;
    vk::Pipeline iq2xxs, iq2s, iq3xxs, q5;
    vk::Pipeline q8, q6, iq4, q2, bf16, fp32;
    explicit Runner(std::filesystem::path dir)
        : swiglu(gpu.pipeline(dir / "swiglu.spv",sizeof(ActivationArgs))),
          iq2xxs(gpu.pipeline(dir / "expert.spv", sizeof(ExpertArgs), {GGML_TYPE_IQ2_XXS})),
          iq2s(gpu.pipeline(dir / "expert.spv", sizeof(ExpertArgs), {GGML_TYPE_IQ2_S})),
          iq3xxs(gpu.pipeline(dir / "expert.spv", sizeof(ExpertArgs), {GGML_TYPE_IQ3_XXS})),
          q5(gpu.pipeline(dir / "expert.spv", sizeof(ExpertArgs), {GGML_TYPE_Q5_0})),
          q8(gpu.pipeline(dir / "q8.spv", sizeof(Args))),
          q6(gpu.pipeline(dir / "q8.spv", sizeof(Args), {GGML_TYPE_Q6_K})),
          iq4(gpu.pipeline(dir / "q8.spv", sizeof(Args), {GGML_TYPE_IQ4_NL})),
          q2(gpu.pipeline(dir / "q8.spv", sizeof(Args), {GGML_TYPE_Q2_0})),
          bf16(gpu.pipeline(dir / "bf16.spv", sizeof(Args))),
          fp32(gpu.pipeline(dir / "bf16.spv", sizeof(Args), {1})) {
        for (auto type : {GGML_TYPE_IQ2_XXS,GGML_TYPE_IQ2_S,GGML_TYPE_IQ3_XXS,GGML_TYPE_Q5_0})
            job_pipelines.emplace(type,gpu.pipeline(dir/"jobs-flash_next_expert.spv",sizeof(JobsArgs),{uint32_t(type)}));
        for (auto type : {GGML_TYPE_Q8_0,GGML_TYPE_Q6_K,GGML_TYPE_IQ4_NL,GGML_TYPE_Q2_0})
            job_pipelines.emplace(type,gpu.pipeline(dir/"jobs-gguf_q8_0.spv",sizeof(JobsArgs),{uint32_t(type)}));
        for (auto type : {GGML_TYPE_Q8_0,GGML_TYPE_Q6_K,GGML_TYPE_IQ4_NL,GGML_TYPE_Q2_0})
            prefill.emplace(type,gpu.pipeline(dir/"q8.spv",sizeof(Args),{uint32_t(type),4u}));
        for (auto type : {GGML_TYPE_Q8_0,GGML_TYPE_Q6_K})
            wide.emplace(type,gpu.pipeline(dir/"q8.spv",sizeof(Args),{uint32_t(type),8u}));
        // Decode one positive unit-scale group per index, once per engine.
        auto *dst = static_cast<uint8_t *>(grids.map);
        for (auto type : {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS}) {
            int entries = type == GGML_TYPE_IQ2_S ? 1024 : 256;
            for (int i=0; i<entries; ++i) {
                alignas(32) uint8_t block[128] = {};
                block[1] = type == GGML_TYPE_IQ3_XXS ? 0x44 : 0x48;
                block[2] = uint8_t(i);
                if (type == GGML_TYPE_IQ2_S) block[66] = uint8_t(i>>8);
                float values[256];
                ggml_get_type_traits(type)->to_float(block,values,256);
                for (int j=0; j<8; ++j) {
                    const uint8_t v=uint8_t(values[j]);
                    if (!v || v>127) nonzeroIQ=false;
                    *dst++=v;
                }
            }
        }
        // A second view of IQ3_XXS, at byte offset 2048 from its byte grid.
        // Each entry is four small integers, all exactly representable in FP16.
        const auto *iq3=dst-256*8;
        for (int i=0; i<256; ++i) {
            for (int j=0; j<4; ++j) {
                const _Float16 h=iq3[i*8+j];
                std::memcpy(dst,&h,sizeof(h));
                dst+=sizeof(h);
            }
        }
    }
    ~Runner() {
        for (auto &buf : arena) gpu.free(buf);
        for (auto &slab : slabs) gpu.free(slab);
        for (auto &entry : banks) gpu.free(entry.second.buffer);
        gpu.free(packed_jobs);
        gpu.free(descriptors);
        gpu.free(activation);
        gpu.free(grids);
        gpu.free(y);
        gpu.free(x);
        gpu.free(w);
    }
};
std::unique_ptr<Runner> runner;
using Clock = std::chrono::steady_clock;
struct Profile { double staging = 0, unpack = 0, dispatch = 0; uint64_t tiles = 0, bytes = 0, expert_bytes = 0, hits = 0, misses = 0; };
Profile profile;
const bool profiling = std::getenv("SHIFTER_FN_PROFILE") != nullptr;
}
extern "C" void fn_profile_reset() { profile = {}; }
extern "C" void fn_profile_read(double *out) {
    out[0] = profile.staging; out[1] = profile.unpack; out[2] = profile.dispatch;
    out[3] = profile.tiles; out[4] = profile.bytes;
}
extern "C" void fn_expert_profile(double *out) {
    out[0] = profile.expert_bytes; out[1] = profile.hits; out[2] = profile.misses;
}
extern "C" int fn_init(const char *dir) {
    try { runner = std::make_unique<Runner>(dir); return 0; }
    catch (const std::exception &e) { fprintf(stderr, "%s\n", e.what()); return -1; }
}
extern "C" bool fn_topk(const float *x,int n,int k,int32_t *out) {
    return flash_topk::order(x,n,k,out);
}
extern "C" int fn_rows(int type, const void *src, float *out, int64_t count) {
    if (type == GGML_TYPE_F32) { memcpy(out, src, count * sizeof(float)); return 0; }
    auto convert = ggml_get_type_traits(ggml_type(type))->to_float;
    if (!convert) return -1;
    convert(src, out, count);
    return 0;
}
static vk::Pipeline *select_kernel(Runner &r, int type, uint64_t &grid, bool &expert_kernel) {
        vk::Pipeline *kernel = nullptr;
        grid = r.grids.address;
        expert_kernel = true;
        switch (type) {
            case GGML_TYPE_IQ2_XXS: kernel = &r.iq2xxs; break;
            case GGML_TYPE_IQ2_S: kernel = &r.iq2s; grid += 256*8; break;
            case GGML_TYPE_IQ3_XXS: kernel = &r.iq3xxs; grid += (256+1024)*8; break;
            case GGML_TYPE_Q5_0: kernel = &r.q5; break;
            default: expert_kernel = false; break;
        }
        switch (type) {
            case GGML_TYPE_Q8_0: kernel = &r.q8; break;
            case GGML_TYPE_Q6_K: kernel = &r.q6; break;
            case GGML_TYPE_IQ4_NL: kernel = &r.iq4; break;
            case GGML_TYPE_Q2_0: kernel = &r.q2; break;
            case GGML_TYPE_BF16: kernel = &r.bf16; break;
            case GGML_TYPE_F32: kernel = &r.fp32; break;
        }
        return kernel;
}
static int project(uint32_t batch, bool retain, int type, const char *src, const float *in, float *out,
                       uint32_t k, uint32_t n) {
    try {
        auto &r = *runner;
        if (!batch || !k || k % 8 || size_t(k)*batch*4 > r.x.size) return -1;
        size_t stride = ggml_row_size(ggml_type(type), k);
        uint64_t grid;
        bool expert_kernel;
        auto *kernel = select_kernel(r,type,grid,expert_kernel);
        bool direct = kernel != nullptr;
        size_t tile_stride = direct ? stride : size_t(k)*4;
        auto &pipe = direct ? *kernel : r.fp32;
        memcpy(r.x.map, in, size_t(k)*batch*4);
        // A resident tiled output head can fill one readback buffer. No host
        // access is needed between tiles, so wait only after the last dispatch.
        if (retain && direct && size_t(n)*tile_stride>tile_bytes &&
            size_t(n)*batch*4<=r.y.size) {
            std::vector<Args> tiles;
            auto start=profiling ? Clock::now() : Clock::time_point{};
            uint32_t row=0;
            while (row<n) {
                uint32_t count=std::min<size_t>(n-row,tile_bytes/tile_stride);
                bool copied=false;
                uint64_t address=r.retain(src+row*stride,count*stride,copied);
                if (!address) break;
                tiles.push_back({address,r.x.address,r.y.address+size_t(row)*batch*4,k,count});
                if (profiling && copied) profile.bytes+=count*stride;
                row+=count;
            }
            if (profiling) profile.staging+=std::chrono::duration<double>(Clock::now()-start).count();
            if (row==n) {
                start=profiling ? Clock::now() : Clock::time_point{};
                r.gpu.begin();
                for (auto args : tiles) {
                    if (expert_kernel) r.gpu.dispatch(pipe,ExpertArgs{args,grid},(args.rows+3)/4,batch);
                    else r.dense(pipe,type,args,batch);
                }
                r.gpu.host_barrier();
                r.gpu.submit_wait();
                if (profiling) {
                    ++profile.tiles;
                    profile.dispatch+=std::chrono::duration<double>(Clock::now()-start).count();
                }
                if(batch==1) memcpy(out,r.y.map,size_t(n)*4);
                else {
                    size_t first=0;
                    for(auto &tile:tiles) {
                        auto *src=static_cast<float*>(r.y.map)+first*batch;
                        for(uint32_t t=0;t<batch;t++)
                            memcpy(out+size_t(t)*n+first,src+size_t(t)*tile.rows,tile.rows*4);
                        first+=tile.rows;
                    }
                }
                return 0;
            }
        }
        for (uint32_t row = 0; row < n;) {
            uint32_t cnt = std::min<size_t>({n-row, tile_bytes/tile_stride, r.y.size/(4*batch)});
            if (!cnt) return -1;
            auto start = profiling ? Clock::now() : Clock::time_point{};
            bool copied = false;
            uint64_t resident = retain && direct ? r.retain(src+row*stride,cnt*stride,copied) : 0;
            if (direct && !resident) memcpy(r.w.map, src + row*stride, cnt*stride);
            else if (!direct && fn_rows(type, src + row*stride, static_cast<float *>(r.w.map), int64_t(cnt)*k)) return -1;
            if (profiling) {
                (direct ? profile.staging : profile.unpack) += std::chrono::duration<double>(Clock::now()-start).count();
                if (!resident || copied) profile.bytes += cnt * tile_stride;
                ++profile.tiles;
                start = Clock::now();
            }
            Args args{resident ? resident : r.w.address,r.x.address,r.y.address,k,cnt};
            r.gpu.begin();
            if (expert_kernel) r.gpu.dispatch(pipe,ExpertArgs{args,grid},(cnt+3)/4,batch);
            else r.dense(pipe,type,args,batch);
            r.gpu.host_barrier();
            r.gpu.submit_wait();
            if (profiling) profile.dispatch += std::chrono::duration<double>(Clock::now()-start).count();
            for (uint32_t t=0; t<batch; ++t)
                memcpy(out+size_t(t)*n+row,static_cast<float *>(r.y.map)+size_t(t)*cnt,size_t(cnt)*4);
            row += cnt;
        }
        return 0;
    } catch (const std::exception &e) { fprintf(stderr,"%s\n",e.what()); return -1; }
}

extern "C" int fn_proj(int type, const char *src, const float *in, float *out,
                       uint32_t k, uint32_t n) {
    return project(1,false,type,src,in,out,k,n);
}
extern "C" int fn_dense(int type, const char *src, const float *in, float *out,
                        uint32_t k, uint32_t n) {
    return project(1,true,type,src,in,out,k,n);
}

extern "C" int fn_batch(int type, const char *src, const float *in, float *out,
                        uint32_t k, uint32_t n, uint32_t batch) {
    return project(batch,true,type,src,in,out,k,n);
}

// All selected slices belong to one GGUF tensor, in router order. Each wave
// stages disjoint weights and outputs before submitting one command buffer.
extern "C" int fn_experts(int type, const char *src, const int32_t *selected,
                          const float *in, float *out, uint32_t k, uint32_t n,
                          uint32_t count, bool broadcast) {
    try {
        auto &r = *runner;
        bool expert_kernel;
        uint64_t grid;
        auto *pipe = select_kernel(r,type,grid,expert_kernel);
        if (!pipe || !k || !n) return -1;
        size_t bytes = ggml_row_size(ggml_type(type),k) * n;
        size_t step = (bytes + 15) & ~size_t(15);
        size_t capacity = std::min(tile_bytes/step, r.y.size/(4*n));
        if (!broadcast) capacity = std::min(capacity, r.x.size/(4*k));
        if (!capacity || size_t(k)*4 > r.x.size) return -1;
        for (uint32_t first=0; first<count;) {
            uint32_t batch = std::min<size_t>(count-first,capacity);
            auto start = profiling ? Clock::now() : Clock::time_point{};
            memcpy(r.x.map, in+(broadcast ? 0 : size_t(first)*k),
                   size_t(broadcast ? 1 : batch)*k*4);
            for (uint32_t i=0; i<batch; ++i)
                memcpy(static_cast<char *>(r.w.map)+i*step,src+size_t(selected[first+i])*bytes,bytes);
            if (profiling) {
                profile.staging += std::chrono::duration<double>(Clock::now()-start).count();
                profile.bytes += batch*bytes; profile.expert_bytes += batch*bytes;
                ++profile.tiles;
                start = Clock::now();
            }
            r.gpu.begin();
            for (uint32_t i=0; i<batch; ++i) {
                Args args{r.w.address+i*step, r.x.address+(broadcast ? 0 : size_t(i)*k*4),
                          r.y.address+size_t(i)*n*4,k,n};
                if (expert_kernel) r.gpu.dispatch(*pipe,ExpertArgs{args,grid},(n+3)/4);
                else r.gpu.dispatch(*pipe,args,(n+3)/4);
            }
            r.gpu.host_barrier();
            r.gpu.submit_wait();
            if (profiling) profile.dispatch += std::chrono::duration<double>(Clock::now()-start).count();
            memcpy(out+size_t(first)*n,r.y.map,size_t(batch)*n*4);
            first += batch;
        }
        return 0;
    } catch (const std::exception &e) { fprintf(stderr,"%s\n",e.what()); return -1; }
}

// Group all prompt positions by routed expert. Each wave fits in its layer's
// bounded weight bank. Slot addresses stay valid until the wave fence signals.
extern "C" int fn_routed(const int32_t *types, const char *const *src,
                         const int32_t *top, const float *x, float *out,
                         uint32_t h, uint32_t f, uint32_t used, uint32_t tokens) {
    try {
        auto &r = *runner;
        const uint32_t jobs = used*tokens;
        if (!jobs || size_t(jobs)*3*sizeof(Job)>r.descriptors.size || size_t(jobs)*h*4 > r.y.size || size_t(tokens)*h*4 > r.x.size ||
            size_t(jobs)*f*8 > r.activation.size) return -1;
        const std::array<uint32_t,3> cols{h,h,f}, rows{f,f,h};
        std::array<size_t,3> bytes, offsets;
        std::array<vk::Pipeline *,3> pipes;
        std::array<uint64_t,3> grids;
        std::array<bool,3> iq;
        size_t stride = 0;
        for (int j=0; j<3; ++j) {
            pipes[j] = select_kernel(r,types[j],grids[j],iq[j]);
            if (!pipes[j]) return -1;
            bytes[j] = ggml_row_size(ggml_type(types[j]),cols[j])*rows[j];
            offsets[j] = stride;
            stride += (bytes[j]+15) & ~size_t(15);
        }
        auto &bank = r.banks[src[0]];
        bool full = r.experts.count(src[0]);
        if (!full && bank.expert.empty()) {
            size_t slots = std::min<size_t>(192,(320u<<20)/stride);
            if (!slots) return 1;
            try { bank.buffer = r.gpu.alloc_host(slots*stride,"layer expert bank"); }
            catch (const vk::Error &) { return 1; }
            bank.expert.assign(slots,-1);
            bank.age.assign(slots,0);
        }
        std::vector<uint32_t> order(jobs);
        std::iota(order.begin(),order.end(),0);
        std::stable_sort(order.begin(),order.end(),[&](uint32_t a,uint32_t b){return top[a]<top[b];});
        memcpy(r.x.map,x,size_t(tokens)*h*4);
        std::vector<uint64_t> weights(jobs);
        uint64_t gate = r.activation.address, up = gate + size_t(jobs)*f*4;
        for (uint32_t first=0; first<jobs;) {
            auto start = profiling ? Clock::now() : Clock::time_point{};
            uint32_t end=first, unique=0;
            if (full) end=jobs;
            while (end<jobs && unique<bank.expert.size()) {
                int expert = top[order[end]];
                auto it = std::find(bank.expert.begin(),bank.expert.end(),expert);
                size_t slot = it-bank.expert.begin();
                if (it==bank.expert.end()) {
                    slot = std::min_element(bank.age.begin(),bank.age.end())-bank.age.begin();
                    auto *dst = static_cast<char *>(bank.buffer.map)+slot*stride;
                    for (int j=0; j<3; ++j)
                        memcpy(dst+offsets[j],src[j]+size_t(expert)*bytes[j],bytes[j]);
                    bank.expert[slot]=expert;
                    if (profiling) {
                        auto copied = bytes[0]+bytes[1]+bytes[2];
                        profile.bytes+=copied; profile.expert_bytes+=copied; ++profile.misses;
                    }
                } else if (profiling) ++profile.hits;
                bank.age[slot]=++bank.clock;
                do {
                    weights[end]=bank.buffer.address+slot*stride;
                    ++end;
                } while (end<jobs && top[order[end]]==expert);
                ++unique;
            }
            if (profiling) {
                profile.staging+=std::chrono::duration<double>(Clock::now()-start).count();
                ++profile.tiles;
                start=Clock::now();
            }
            auto *desc=static_cast<Job *>(r.descriptors.map);
            for (uint32_t i=first;i<end;++i) {
                uint64_t input=r.x.address+size_t(order[i]/used)*h*4;
                auto address = [&](int j) {
                    return full ? r.experts.at(src[j])+size_t(top[order[i]])*bytes[j] : weights[i]+offsets[j];
                };
                desc[i]={address(0),input,gate+size_t(i)*f*4};
                desc[jobs+i]={address(1),input,up+size_t(i)*f*4};
                desc[2*jobs+i]={address(2),gate+size_t(i)*f*4,r.y.address+size_t(order[i])*h*4};
            }
            // Put complete groups of four first. Descriptors carry the
            // original scatter addresses, including the gate/up pairing.
            uint32_t grouped=0;
            if(full && tokens>=16 && r.can_group(types[2],cols[2])) {
                for(uint32_t i=0;i+3<jobs;) {
                    if(top[order[i]]!=top[order[i+3]]) { ++i; continue; }
                    for(int j=0;j<3;j++)
                        for(int k=0;k<4;k++)
                            std::swap(desc[j*jobs+grouped+k],desc[j*jobs+i+k]);
                    i+=4;
                    grouped+=4;
                }
            }
            r.gpu.begin();
            auto dispatch = [&](int j) {
                auto it = r.job_pipelines.find(types[j]);
                if (it != r.job_pipelines.end()) {
                    JobsArgs args{r.descriptors.address+(j*jobs+first)*sizeof(Job),grids[j],cols[j],rows[j]};
                    uint32_t packed = r.can_group(types[j],cols[j]) ? grouped : 0;
                    if (packed) {
                        r.gpu.dispatch(r.expert(types[j],cols[j],1),args,(rows[j]+3)/4,packed/4);
                        args.jobs+=packed*sizeof(Job);
                    }
                    if(end-first>packed)
                        r.gpu.dispatch(it->second,args,(rows[j]+3)/4,end-first-packed);
                } else {
                    for (uint32_t i=first;i<end;++i) {
                        auto &d=desc[j*jobs+i];
                        Args args{d.weights,d.input,d.output,cols[j],rows[j]};
                        r.gpu.dispatch(*pipes[j],args,(rows[j]+3)/4);
                    }
                }
            };
            dispatch(0);
            dispatch(1);
            r.gpu.barrier();
            ActivationArgs act{gate+size_t(first)*f*4,up+size_t(first)*f*4,(end-first)*f};
            r.gpu.dispatch(r.swiglu,act,(act.n+127)/128);
            r.gpu.barrier();
            dispatch(2);
            r.gpu.host_barrier();
            r.gpu.submit_wait();
            if (profiling) profile.dispatch+=std::chrono::duration<double>(Clock::now()-start).count();
            first=end;
        }
        memcpy(out,r.y.map,size_t(jobs)*h*4);
        return 0;
    } catch (const std::exception &e) { fprintf(stderr,"%s\n",e.what()); return -1; }
}

// Independent dense projections share one activation upload and one fence.
extern "C" int fn_parallel(const int32_t *types, const char *const *src,
                           const uint32_t *rows, const float *input, float *out,
                           uint32_t k, uint32_t batch, uint32_t count) {
    try {
        auto &r = *runner;
        if (!batch || !count || count>8 || size_t(k)*batch*4>r.x.size) return 1;
        size_t outputs=0;
        std::array<vk::Pipeline *,8> pipes;
        std::array<Args,8> args;
        auto start=profiling ? Clock::now() : Clock::time_point{};
        for (uint32_t j=0;j<count;++j) {
            uint64_t grid;
            bool extended;
            pipes[j]=select_kernel(r,types[j],grid,extended);
            if (!pipes[j] || extended || outputs+size_t(rows[j])*batch>r.y.size/4) return 1;
            size_t bytes=ggml_row_size(ggml_type(types[j]),k)*rows[j];
            bool copied=false;
            uint64_t address=r.retain(src[j],bytes,copied);
            if (!address) return 1;
            if (profiling && copied) profile.bytes+=bytes;
            args[j]={address,r.x.address,r.y.address+4*outputs,k,rows[j]};
            outputs+=size_t(rows[j])*batch;
        }
        memcpy(r.x.map,input,size_t(k)*batch*4);
        if (profiling) {
            profile.staging+=std::chrono::duration<double>(Clock::now()-start).count();
            ++profile.tiles; start=Clock::now();
        }
        r.gpu.begin();
        for (uint32_t j=0;j<count;++j) r.dense(*pipes[j],types[j],args[j],batch);
        r.gpu.host_barrier();
        r.gpu.submit_wait();
        if (profiling) profile.dispatch+=std::chrono::duration<double>(Clock::now()-start).count();
        memcpy(out,r.y.map,outputs*4);
        return 0;
    } catch (const std::exception &e) { fprintf(stderr,"%s\n",e.what()); return -1; }
}

// One head fits in L2. Reuse its decayed state for the rank-one update
// before advancing to the next head, without materializing a full outer product.
extern "C" void fn_gdn(float *state, const float *decay, const float *beta,
                       const float *q, const float *k, const float *v,
                       float *out, int heads) {
    constexpr int n = 128;
    for (int h = 0; h < heads; ++h) {
        float delta[n] = {};
        for (int i = 0; i < n; ++i) {
            float *row = state + i*n;
            for (int j = 0; j < n; ++j) {
                row[j] *= decay[h];
                delta[j] += k[i]*row[j];
            }
        }
        for (int j = 0; j < n; ++j) {
            delta[j] = (v[j]-delta[j])*beta[h];
            out[j] = 0;
        }
        for (int i = 0; i < n; ++i) {
            float *row = state + i*n;
            for (int j = 0; j < n; ++j) {
                row[j] += k[i]*delta[j];
                out[j] += q[i]*row[j];
            }
        }
        state += n*n;
        q += n;
        k += n;
        v += n;
        out += n;
    }
}

// Optional single-sequence graph. The Python planner owns tensor shapes and
// emits fixed-size records; device addresses stay valid until Runner teardown.


// Replicate only dense matrices used by the single-token graph. Prompt
// kernels and partial projections still read the original GGUF layout.
extern "C" void fn_repack(const char *src,uint32_t type,uint32_t k,uint32_t n) {
    auto &r=*runner;
    const auto bytes=flash_repack::size_bytes(type,k,n);
    if (!bytes || bytes>Runner::slab_bytes) return;
    auto it=r.resident.find(src);
    if (it==r.resident.end() || it->second.bytes!=bytes || r.repacked.count(it->second.address)) return;
    try {
        if (r.pack_cursor+bytes>Runner::slab_bytes) {
            if (r.pack_count>=80) return;
            r.pack_slab=r.arena.size();
            r.arena.push_back(r.gpu.alloc_host(Runner::slab_bytes,"decode layout"));
            r.pack_count++;
            r.pack_cursor=0;
        }
        auto &buf=r.arena[r.pack_slab];
        if (!flash_repack::pack(static_cast<char *>(buf.map)+r.pack_cursor,src,type,k,n)) return;
        r.invalidate_plans();
        r.repacked.emplace(it->second.address,Runner::Matrix{buf.address+r.pack_cursor,type,k,n});
        r.pack_cursor+=(bytes+15)&~size_t(15);
    } catch (const std::exception &e) {
        r.pack_count=80;
        fprintf(stderr,"decode layout unavailable: %s\n",e.what());
    }
}

static bool fuse_hc_up(Runner &r,const DecodeOp *ops,size_t count,uint32_t batch=1) {
    if (count<3 || ops[1].op!=10) return false;
    auto op=ops[0].op, next=ops[2].op;
    if (op!=12 || next!=2) return false;
    auto a=ops[0].arg, b=ops[2].arg;
    if (a[0]!=8 || a[4]!=320 || a[5]!=10240 || b[1]!=a[3]) return false;
    auto addr=r.lookup(8,a[1],320,10240);
    struct Mix { uint64_t weights, lo, norm, out; };
    // Widths seven and eight suffer from register pressure on wave32.
    // For unpacked Q8 the dedicated four-token verifier also wins.
    if (batch==4 && !addr) return false;
    auto &pipeline = batch==1 ? r.hc_up[addr!=0] : r.hc_up_batch[batch][addr!=0];
    r.gpu.dispatch(pipeline,Mix{addr?addr:a[1],a[2],b[0],b[2]},640);
    return true;
}
extern "C" int fn_graph_init(const char *dir) {
    try {
        auto &r=*runner;
        r.invalidate_plans();
        // A half-unrolled grouped kernel wins on dense synthetic jobs but can
        // lose on small, mixed expert batches. Keep it independently selectable.
        const char *halfEnv=std::getenv("SHIFTER_FN_IQ_HALF");
        const bool halfIQ=halfEnv && std::strcmp(halfEnv,"1")==0;
        const char *tableEnv=std::getenv("SHIFTER_FN_IQ3_F16");
        const bool iq3Half=tableEnv && std::strcmp(tableEnv,"1")==0 && r.nonzeroIQ;
        const char *route=std::getenv("SHIFTER_FN_BATCH_ROUTER");
        const bool batchRoute=route && std::strcmp(route,"1")==0;
        const char *exactEnv=std::getenv("SHIFTER_FN_MOE_EXACT");
        r.exactPack={};
        if (batchRoute && exactEnv && std::strcmp(exactEnv,"1")==0)
            r.exactPack=r.gpu.pipeline(std::filesystem::path(dir)/"exact-v1.spv",96);
        for(unsigned type:{16u,18u,22u,6u,20u,42u}) {
            bool iq=type==16 || type==18 || type==22;
            for(unsigned g=0;g<(r.exactPack.pipeline?flash_exact::maxWidth:5u);g++) {
                const unsigned width=flash_exact::widths[g];
                const char *shader;
                if (!iq) shader=g==3 ? "down-single.spv" : "down.spv";
                else if (g==3 && r.nonzeroIQ)
                    shader=type==GGML_TYPE_IQ2_S ? "iq-single-pairs.spv" : "iq-single.spv";
                else
                    // Only widths 2..4 have the optional half-unrolled path.
                    shader=halfIQ && width>=2 && width<=4 ? "iq-half.spv" : "iq.spv";
                const auto path=std::filesystem::path(dir)/shader;
                if (iq3Half && type==GGML_TYPE_IQ3_XXS)
                    r.routed[type][g]=r.gpu.pipeline(path,sizeof(JobsArgs),{type,width,1u});
                else
                    r.routed[type][g]=r.gpu.pipeline(path,sizeof(JobsArgs),{type,width});
            }
        }
        for(unsigned i=0;i<2;++i)
            r.attention[i]=r.gpu.pipeline(std::filesystem::path(dir)/"attention.spv",96,{i});
        for(int type : {0,8,14,30})
            r.tile64.emplace(type,r.gpu.pipeline(std::filesystem::path(dir)/"tile.spv",sizeof(Runner::Gemm),{uint32_t(type)}));
        for(auto type : {GGML_TYPE_Q8_0,GGML_TYPE_Q6_K,GGML_TYPE_F32})
            r.tiled.emplace(type,r.gpu.pipeline(std::filesystem::path(dir)/"dense.spv",sizeof(Runner::Gemm),{uint32_t(type)}));
        for(auto type : {GGML_TYPE_Q8_0,GGML_TYPE_Q6_K,GGML_TYPE_F32})
            r.verify.emplace(type,r.gpu.pipeline(std::filesystem::path(dir)/"verify4.spv",sizeof(Args),{uint32_t(type)}));
        r.one6=r.gpu.pipeline(std::filesystem::path(dir)/"verify4.spv",sizeof(Args),{GGML_TYPE_Q6_K,1u});
        r.four6=r.gpu.pipeline(std::filesystem::path(dir)/"gemv.spv",sizeof(Args),{GGML_TYPE_Q6_K,4u,4u});
        for(auto type : {GGML_TYPE_Q8_0,GGML_TYPE_Q6_K})
            r.verify8.emplace(type,r.gpu.pipeline(std::filesystem::path(dir)/"gemv.spv",sizeof(Args),{uint32_t(type),8u,2u}));
        r.verify8.emplace(GGML_TYPE_F32,r.gpu.pipeline(std::filesystem::path(dir)/"verify4.spv",sizeof(Args),{GGML_TYPE_F32,8u}));
        for(unsigned i=0;i<2;i++)
            r.qsa[i]=r.gpu.pipeline(std::filesystem::path(dir)/"qsa.spv",72,{i});
        const auto deferred = std::getenv("SHIFTER_FN_FUSE_COMMIT");
        if (deferred && std::strcmp(deferred,"1")==0)
            r.commitVerify = r.gpu.pipeline(std::filesystem::path(dir)/"commit-v1.spv",96,{15u,1u});
        const auto deviceHead = std::getenv("SHIFTER_FN_GPU_HEAD");
        if (r.packedVerify && deviceHead && std::strcmp(deviceHead,"1")==0) {
            auto path=std::filesystem::path(dir);
            r.headCommands=r.gpu.alloc(8*12,"greedy verifier indirect commands");
            r.partialMax=r.gpu.pipeline(path/"winner.spv",sizeof(Runner::HeadPush),{0u});
            r.finalMax=r.gpu.pipeline(path/"winner.spv",sizeof(Runner::HeadPush),{1u});
            r.proof=r.gpu.pipeline(path/"proof-v1.spv",sizeof(Runner::HeadPush));
            r.selectWidth=r.gpu.pipeline(path/"select-v1.spv",sizeof(Runner::HeadPush));
            for (unsigned type:{8u,14u}) for (unsigned t=1;t<=8;t++)
                r.tails[type==14][t]=r.gpu.pipeline(path/"tail-v1.spv",sizeof(Runner::HeadPush),{type,t});
        }
        r.q6Full={};
        r.q8Full={};
        r.verifyWaves=4;
        if (r.packedVerify) {
            const auto waves=std::getenv("SHIFTER_FN_VERIFY_WAVES");
            if (waves && std::strcmp(waves,"8")==0) r.verifyWaves=8;
            if (waves && std::strcmp(waves,"auto")==0) r.verifyWaves=0;
            const auto full8=std::getenv("SHIFTER_FN_Q8_FULL");
            if (full8 && std::strcmp(full8,"1")==0)
                r.q8Full=r.gpu.pipeline(std::filesystem::path(dir)/"verify-q6-full.spv",sizeof(Args),{8u,1u,2u});
            const auto full=std::getenv("SHIFTER_FN_Q6_FULL");
            if (full && std::strcmp(full,"1")==0)
                r.q6Full=r.gpu.pipeline(std::filesystem::path(dir)/"verify-q6-full.spv",sizeof(Args),{14u,1u,2u});
            for(unsigned type:{8u,14u}) for(unsigned t:{1u,2u,3u,4u,8u})
                r.short_rows[type==14][t]=r.verify_kernel(dir,type,t,2);
        }
        r.dualAttention={};
        const auto queryMode=std::getenv("SHIFTER_FN_ATT_Q");
        if (queryMode && std::strcmp(queryMode,"dual")==0)
            r.dualAttention=r.gpu.pipeline(std::filesystem::path(dir)/"attention-dual.spv",96,{0u,3u,1u});
        for(unsigned t : {2u,3u,5u,6u,7u}) {
            r.short_fp[t]=r.gpu.pipeline(std::filesystem::path(dir)/"verify4.spv",sizeof(Args),{0u,t});
            for(unsigned i=0;i<2;++i) {
                unsigned type=i?14u:8u;
                r.short_packed[i][t]=r.gpu.pipeline(std::filesystem::path(dir)/"repack.spv",sizeof(Args),{type,t});
                if(t>=5)
                    r.short_rows[i][t]=r.verify_kernel(dir,type,t,2);
            }
        }
        r.router=r.gpu.pipeline(std::filesystem::path(dir)/"router.spv",96);
        if(batchRoute)
            r.batchRouter=r.gpu.pipeline(std::filesystem::path(dir)/"router.spv",96,{1u});
        else
            r.batchRouter={};
        r.select=r.gpu.pipeline(std::filesystem::path(dir)/"select.spv",72);
        r.index=r.gpu.pipeline(std::filesystem::path(dir)/"index.spv",80);
        for(unsigned i=0;i<2;++i) {
            r.split[i]=r.gpu.pipeline(std::filesystem::path(dir)/"split.spv",96,{i});
            r.packed[i]=r.gpu.pipeline(std::filesystem::path(dir)/"repack.spv",sizeof(Args),{i?14u:8u,1u});
            r.hc_up[i]=r.gpu.pipeline(std::filesystem::path(dir)/"hc_up.spv",32,{i});
            if (r.fuse_hc_batch)
                for (uint32_t batch=2;batch<=6;++batch)
                    r.hc_up_batch[batch][i]=r.gpu.pipeline(std::filesystem::path(dir)/"hc_up.spv",32,{i,batch});
        }
        auto root=std::filesystem::path(dir);
        r.split_short=r.gpu.pipeline(root/"split.spv",96,{0u,6u,1u});
        r.split_wide=r.gpu.pipeline(root/"split.spv",96,{0u,12u,1u});
        for(unsigned i=0;i<2;++i)
            r.strip[i]=r.gpu.pipeline(root/"attention.spv",96,{i,3u,1u});
        if(r.packedVerify)
            for(unsigned i=0;i<2;++i) for(unsigned t=4+i;t<=8;++t)
                r.triple[i][t]=r.verify_kernel(root,i?14u:8u,t,3);
        r.gdn=r.gpu.pipeline(std::filesystem::path(dir)/"gdn.spv",96);
        r.gdnLDS={};
        const auto gdnLDS=std::getenv("SHIFTER_FN_GDN_LDS");
        if (gdnLDS && std::strcmp(gdnLDS,"1")==0)
            r.gdnLDS=r.gpu.pipeline(root/"gdn-lds8.spv",96);
        r.pack=r.gpu.pipeline(std::filesystem::path(dir)/"pack.spv",96,{0u});
        if(batchRoute)
            r.shortPack=r.gpu.pipeline(std::filesystem::path(dir)/"pack.spv",96,{2u});
        for(unsigned i=0;i<18;i++)
            r.prompt.push_back(r.gpu.pipeline(std::filesystem::path(dir)/"decode.spv",96,{i,1u}));
        if (r.gpu.info().cooperativeMatrix && std::getenv("SHIFTER_FN_WMMA") && std::string(std::getenv("SHIFTER_FN_WMMA"))=="1") {
            for(auto type : {GGML_TYPE_Q8_0,GGML_TYPE_Q6_K})
                r.coop.emplace(type,r.gpu.pipeline(std::filesystem::path(dir)/"gemm.spv",sizeof(Runner::Gemm),{uint32_t(type)}));
            if (r.w.size>=Runner::packBytes && r.w.address%16==0) {
                for (auto type : {GGML_TYPE_Q8_0,GGML_TYPE_Q6_K})
                    r.packedGemm[type==GGML_TYPE_Q6_K]=r.gpu.pipeline(root/"gemm-packed-x.spv",
                        sizeof(Runner::Gemm),{uint32_t(type)});
                r.packX=r.gpu.pipeline(root/"pack-x.spv",sizeof(Runner::PackX));
            }
            r.index_mm=r.gpu.pipeline(std::filesystem::path(dir)/"index_mm.spv",80);
            const auto tail16=std::getenv("SHIFTER_FN_MOE_TAIL16");
            const uint32_t tiny=tail16 && std::strcmp(tail16,"128")==0 ? 128u :
                                tail16 && std::strcmp(tail16,"256")==0 ? 256u : 0u;
            r.mmgroup=r.gpu.pipeline(root/"group.spv",96,{64u});
            r.tinyGroup={};
            if (tiny) r.tinyGroup=r.gpu.pipeline(root/"group.spv",96,{64u,tiny});
            r.moeTiny.clear();
            r.moePackedTiny.clear();
            const auto packMoe=std::getenv("SHIFTER_FN_MOE_PACK_X");
            r.moePacked.clear();
            r.moePackedTail.clear();
            const bool selective=packMoe && std::strcmp(packMoe,"auto")==0;
            if (r.packX.pipeline && packMoe && (selective || std::strcmp(packMoe,"1")==0))
                for(unsigned type:{16u,18u,22u}) {
                    if (selective && type==16u) continue;
                    r.moePacked.emplace(type,r.gpu.pipeline(root/"moe.spv",sizeof(JobsArgs),{type,64u,0u,1u}));
                    r.moePackedTail.emplace(type,r.gpu.pipeline(root/"moe.spv",sizeof(JobsArgs),{type,32u,2048u,1u}));
                    if (tiny)
                        r.moePackedTiny.emplace(type,r.gpu.pipeline(root/"moe.spv",sizeof(JobsArgs),{type,16u,1536u,1u,tiny}));
                }
            for(unsigned type:{16u,18u,22u,6u,20u,42u}) {
                auto path=std::filesystem::path(dir)/"moe.spv";
                r.moe.emplace(type,r.gpu.pipeline(path,sizeof(JobsArgs),{type,64u,0u}));
                r.moeTail.emplace(type,r.gpu.pipeline(path,sizeof(JobsArgs),{type,32u,2048u}));
                if (tiny)
                    r.moeTiny.emplace(type,r.gpu.pipeline(path,sizeof(JobsArgs),{type,16u,1536u,0u,tiny}));
            }
            for(auto type : {GGML_TYPE_BF16})
                r.gemm.emplace(type,r.gpu.pipeline(std::filesystem::path(dir)/"bf16mm.spv",sizeof(Runner::Gemm),{uint32_t(type==GGML_TYPE_F32)}));
        }
        for (unsigned i=0;i<17;i++)
            r.decode.push_back(r.gpu.pipeline(std::filesystem::path(dir)/"decode.spv",96,{i}));
        return 0;
    } catch (const std::exception &e) { fprintf(stderr,"%s\n",e.what()); return -1; }
}
extern "C" uint64_t fn_graph_buffer(const char *src, size_t bytes, void **map, bool expert) {
    try {
        auto &r=*runner;
        if (src && !expert) {
            bool copied=false;
            return r.retain(src,bytes,copied);
        }
        r.arena.push_back(r.gpu.alloc_host(bytes,"Flash Next graph"));
        auto &b=r.arena.back();
        *map=b.map;
        if (expert) {
            // Filled directly from GGUF by the planner before first dispatch.
            r.experts.emplace(src,b.address);
        }
        return b.address;
    } catch (const std::exception &e) { fprintf(stderr,"%s\n",e.what()); return 0; }
}
// Check both sides of the optional ABI. Never send new journal pointers
// to an older native library or reduce a tail using an unrelated kernel.
extern "C" int fn_commit_ready() {
    return runner && runner->commitVerify.pipeline;
}
extern "C" uint64_t fn_head_address(uint64_t weights,uint32_t type,uint32_t k,uint32_t n) {
    if (!runner || !runner->proof.pipeline || !k || k%512) return 0;
    return runner->lookup(type,weights,k,n);
}
extern "C" int fn_packed_tile(uint64_t weights,uint32_t type,uint32_t k,uint32_t n) {
    return runner && runner->packedVerify && k && k%512==0 && runner->lookup(type,weights,k,n);
}
extern "C" int fn_graph_run(const DecodeOp *ops, size_t count) {
    try {
        auto &r=*runner;
        auto start=profiling ? Clock::now() : Clock::time_point{};
        bool trace=std::getenv("SHIFTER_FN_TRACE") && count<2048;
        Plan *record = nullptr;
        if (!r.begin_plan(ops, count, 0, trace, record)) {
            if (profiling) {
                ++profile.tiles;
                profile.dispatch += std::chrono::duration<double>(Clock::now()-start).count();
            }
            return 0;
        }
        if(trace) r.gpu.write_ts(0);
        for(size_t i=0;i<count;++i) {
            const auto &o=ops[i];
            auto a=o.arg;
            if(!trace && fuse_hc_up(r,ops+i,count-i)) { i+=2; continue; }
            if(o.op==8)
                r.gpu.dispatch(r.router,static_cast<const void*>(a),1);
            else if(o.op==15 || o.op==16)
                r.gpu.dispatch(r.split[o.op-15],static_cast<const void*>(a),o.op==15?32:24,1);
            else if(o.op<10 || o.op>=14) r.gpu.dispatch(r.decode.at(o.op<10 ? o.op : o.op-4),static_cast<const void*>(a),o.groups);
            else if(o.op==10) r.gpu.barrier();
            else if(o.op==11) r.gpu.dispatch(r.swiglu,ActivationArgs{a[0],a[1],uint32_t(a[2])},o.groups);
            else {
                uint64_t grid;
                bool extended;
                auto pipe=select_kernel(r,a[0],grid,extended);
                if(o.op==12 && pipe && !extended)
                    r.dense(*pipe,a[0],Args{a[1],a[2],a[3],uint32_t(a[4]),uint32_t(a[5])},a[6]==4?4:1);
                else if(o.op==13) {
                    auto &kernel = r.expert(a[0],a[2]);
                    r.gpu.dispatch(kernel,JobsArgs{a[1],grid,uint32_t(a[2]),uint32_t(a[3])},o.groups,10);
                }
                else throw vk::Error("unsupported graph projection");
            }
            if(trace) r.gpu.write_ts(i+1);
        }
        r.gpu.host_barrier();
        r.gpu.submit_wait();
        if (record) record->valid = true;
        if(trace) {
            auto ts=r.gpu.read_ts(count+1);
            for(size_t j=0;j<count;++j) {
                unsigned op=ops[j].op;
                fprintf(stderr,"STAMP %u %u %u %.1f\n",op,
                    op==12 || op==13 ? unsigned(ops[j].arg[0]) : 0,unsigned(ops[j].groups),ts[j+1]-ts[j]);
            }
        }
        if(profiling) {
            ++profile.tiles;
            profile.dispatch+=std::chrono::duration<double>(Clock::now()-start).count();
        }
        return 0;
    } catch (const std::exception &e) { fprintf(stderr,"%s\n",e.what()); return -1; }
}

extern "C" void fn_replay_stats(uint64_t *out) {
    out[0] = runner->calls;
    out[1] = runner->hits;
}

// Separate ABI: callers of fn_replay_stats only allocate two counters.
extern "C" void fn_route_stats(uint64_t *out) {
    out[0] = runner->shortRoutes;
    out[1] = runner->exactRoutes;
}

extern "C" void fn_tiled(bool enabled) { runner->use_tiled=enabled; }

// tools/flash_graph.py::moe + flash_prompt.py. The two barriers around
// gate/up protect w. The intervening shared-down projection (K=640)
// cannot claim w for packed_prompt. Keep other plan shapes unmodified.
static bool pack_moe_plan(const DecodeOp *ops, size_t count) {
    return count>=7 && ops[1].op==11 && ops[2].op==10 &&
        ops[3].op==12 && ops[3].arg[4]==640 &&
        ops[4].op==13 && ops[4].arg[1]==0 && ops[4].arg[2]==2560 &&
        ops[5].op==13 && ops[5].arg[1]==1 && ops[5].arg[2]==2560 &&
        ops[6].op==10;
}

// Only combine gate/up when the original plan uses the same kernel and
// codebook on both sides. The following SwiGLU and down consume the two
// halves of the original activation allocation without any layout change.
static bool exact_moe_plan(const DecodeOp *ops, size_t count, uint32_t batch) {
    if (batch<2 || batch>flash_exact::maxWidth || count<11 || !pack_moe_plan(ops,count) ||
        ops[0].arg[1]!=((15u<<16)+10u*batch))
        return false;
    const auto gate=ops[4].arg, up=ops[5].arg, down=ops[9].arg;
    return (gate[0]==16 || gate[0]==18 || gate[0]==22) && gate[0]==up[0] &&
        gate[3]==640 && up[3]==640 && ops[7].op==11 && ops[8].op==10 &&
        ops[9].op==13 && (down[0]==6 || down[0]==20 || down[0]==42) &&
        down[1]==2 && down[2]==640 && down[3]==2560 && ops[10].op==10;
}

// Prompt records reuse the decode ABI. Projection arguments are contiguous
// across tokens. Indirect commands and sorted job descriptors never leave GPU.
extern "C" int fn_prompt(const DecodeOp *ops, size_t count, uint32_t batch) {
    try {
        auto &r=*runner;
        if(!batch || batch>4096) return -1;
        auto start=profiling ? Clock::now() : Clock::time_point{};
        bool trace=std::getenv("SHIFTER_FN_TRACE") && count<2048;
        uint32_t shortRoutes=0, exactRoutes=0;
        bool group=false, packedMoe=false, tinyMoe=false, exactMoe=false;
        // A single wave per token helps narrow verification batches. Keep
        // the original multi-wave router for long matrix-prefill tiles.
        const bool shortRoute = batch <= 8 && r.batchRouter.pipeline;
        const bool triplets = shortRoute && batch>=3 && batch<8;
        uint64_t packedSource=0;
        uint64_t single=0;
        Plan *record = nullptr;
        if (!r.begin_plan(ops, count, batch, trace, record)) {
            if (profiling) {
                ++profile.tiles;
                profile.dispatch += std::chrono::duration<double>(Clock::now()-start).count();
            }
            return 0;
        }
        if(trace) r.gpu.write_ts(0);
        for(size_t i=0;i<count;i++) {
            auto o=ops[i];
            auto a=o.arg;
            if(!trace && (batch==1 || (r.fuse_hc_batch && batch>=2 && batch<=6)) &&
               fuse_hc_up(r,ops+i,count-i,batch)) { i+=2; continue; }
            if((o.op==15 || o.op==16) && batch<=8){
                // Above four queries, 16 groups per token occupy enough
                // waves for all twelve GQA heads to share each K/V read.
                if (o.op==15 && batch>=3)
                    r.gpu.dispatch(batch>4?r.split_wide:r.split_short,static_cast<const void*>(a),batch,batch>4?16:32);
                else
                    r.gpu.dispatch(r.split[o.op-15],static_cast<const void*>(a),o.op==15?32:24,batch);
            } else if(o.op==15 || o.op==16){
                // Keep nearby queries on the same KV region. The width
                // divides batch exactly so tails never read padded rows.
                uint32_t grid=o.op==15?2*((o.groups+95)/96):2;
                uint32_t strip=batch%32==0?32:(batch%16==0?16:0);
                // Op 15 caps the visible mask at 2051. Only the matching
                // QSA slice still carries ceil((base+batch)/16) in op 23.
                // On the 780M, full prompt tiles retain locality farther
                // into the context than short tiles with disjoint masks.
                const uint32_t maxLength=batch==4096 ? 28672u : 16896u;
                const bool dual=o.op==15 && strip==32 && batch>=128 && r.dualAttention.pipeline &&
                    i>=4 && ops[i-4].op==23 && ops[i-3].op==10 && ops[i-2].op==24 && ops[i-1].op==10 &&
                    ops[i-4].groups>=4096u/16u && ops[i-4].groups<=maxLength/16u;
                if (dual)
                    r.gpu.dispatch(r.dualAttention,static_cast<const void*>(a),strip,2*((o.groups+191)/192),batch/strip);
                else if (strip)
                    r.gpu.dispatch(r.strip[o.op-15],static_cast<const void*>(a),strip,grid,batch/strip);
                else
                    r.gpu.dispatch(r.attention[o.op-15],static_cast<const void*>(a),grid,batch);
            } else if(o.op>=22 && o.op<=24) {
                // Each score tile reuses the same 512-row workspace.
                uint32_t rows=o.op==22 ? batch : uint32_t(a[9]);
                if (!rows || rows>batch || (o.op!=22 && rows>512)) throw vk::Error("invalid QSA slice");
                if (o.op==24)
                    r.gpu.dispatch(r.select,static_cast<const void*>(a),1,rows);
                else if (o.op==23 && rows>=16 && !r.coop.empty())
                    r.gpu.dispatch(r.index_mm,static_cast<const void*>(a),(o.groups+15)/16,(rows+15)/16);
                else if (o.op==23 && rows>=4)
                    r.gpu.dispatch(r.index,static_cast<const void*>(a),(o.groups+1)/2,(rows+3)/4);
                else r.gpu.dispatch(r.qsa[o.op-22],static_cast<const void*>(a),o.groups,rows);
            } else if(o.op==26) {
                r.finish_head(a,batch);
            } else if(o.op==25) {
                r.gpu.dispatch(r.prompt.at(17),static_cast<const void*>(a),o.groups);
            } else if(o.op==19 && a[9]) {
                if (!r.commitVerify.pipeline || !a[8] || batch>8 || a[4]!=batch)
                    throw vk::Error("invalid deferred GDN tile");
                r.gpu.dispatch(r.commitVerify,static_cast<const void*>(a),o.groups);
            } else if(o.op==19 && !a[8] && batch>=32) {
                // Eight waves share the Q/K tile. Keep short tiles and
                // nonstandard records on the original one-wave kernel.
                const bool share=r.gdnLDS.pipeline && batch>=128 && o.groups==1536 && a[4]==batch;
                r.gpu.dispatch(share?r.gdnLDS:r.gdn,static_cast<const void*>(a),share?o.groups/8:o.groups);
            } else if(o.op==8 && batch==1) {
                single=a[2];
                r.gpu.dispatch(r.router,static_cast<const void*>(a),1);
            } else if(o.op==8 && shortRoute) {
                // Emit ten IDs per token. Op 21 groups the same ID layout for
                // both short verification tiles and matrix prompt kernels.
                r.gpu.dispatch(r.batchRouter,static_cast<const void*>(a),1,batch);
            } else if(o.op==21 && batch==1) {
                // Decode router has already written all thirty descriptors.
            } else if(o.op==21){
                a[2]=r.packed_jobs.address;
                exactMoe=shortRoute && r.exactPack.pipeline && exact_moe_plan(ops+i,count-i,batch);
                shortRoutes+=shortRoute;
                exactRoutes+=exactMoe;
                group=(a[1]&(1u<<19)) && batch>=128 && !r.moe.empty();
                // Short tiles regress IQ2_S even with packed activations.
                // Keep one consistent command layout for all three projections.
                tinyMoe=group && r.tinyGroup.pipeline && pack_moe_plan(ops+i,count-i) &&
                    ops[i+4].arg[0]!=22u && ops[i+5].arg[0]!=22u;
                packedMoe=group && !r.moePacked.empty() && a[9] && (a[1]&65535u)==batch*10u &&
                    i && ops[i-1].op==10 && pack_moe_plan(ops+i,count-i) && !(a[9]&15u) &&
                    r.moePacked.count(ops[i+4].arg[0]) && r.moePacked.count(ops[i+5].arg[0]);
                if (packedMoe) {
                    const uint32_t groups=batch*Runner::packCols/8;
                    r.gpu.dispatch(r.packX,Runner::PackX{a[9],r.w.address,groups,0},(groups+127)/128);
                    // Group writes only the pointer. The existing barrier before
                    // gate/up makes both the route table and FP16 data visible.
                    a[9]=r.w.address;
                }
                auto &pack=group?(tinyMoe?r.tinyGroup:r.mmgroup):(shortRoute?r.shortPack:r.pack);
                r.gpu.dispatch(exactMoe?r.exactPack:pack,static_cast<const void*>(a),1);
            } else if(o.op==10) {
                r.gpu.barrier();
                packedSource=0;
            } else if(o.op==11) r.gpu.dispatch(r.swiglu,ActivationArgs{a[0],a[1],uint32_t(a[2])},o.groups/batch,batch);
            else if(o.op==12 || o.op==13) {
                uint64_t grid;
                bool extended;
                int type=a[0];
                auto pipe=select_kernel(r,type,grid,extended);
                if (o.op==12) {
                    if(!pipe || extended) throw vk::Error("unsupported prompt projection");
                    Args args{a[1],a[2],a[3],uint32_t(a[4]),uint32_t(a[5])};
                    if (a[6]==4 || batch<128 || !r.packed_prompt(type,args,batch,packedSource))
                        r.dense(*pipe,type,args,a[6]==4?4*batch:batch);
                } else if(batch==1) {
                    auto &kernel = r.expert(type,a[2]);
                    r.gpu.dispatch(kernel,JobsArgs{single+a[1]*10*sizeof(Job),grid,uint32_t(a[2]),uint32_t(a[3])},o.groups,10);
                } else if(exactMoe) {
                    // Projection one was included in the gate dispatch.
                    if (a[1]!=1) {
                        const bool down=a[1]==2;
                        for (unsigned w=batch;w>0;--w) {
                            JobsArgs args{r.packed_jobs.address+flash_exact::list(w,down),
                                          grid,uint32_t(a[2]),uint32_t(a[3])};
                            auto &kernel=r.expert(type,a[2],flash_exact::slot(w));
                            r.gpu.dispatch_indirect(kernel,args,r.packed_jobs,flash_exact::command(w,down));
                        }
                        if (down) exactMoe=false;
                    }
                } else if(group) {
                    // The lists have disjoint outputs. All use the same
                    // assignment vector and the existing projection barrier.
                    JobsArgs args{r.packed_jobs.address,grid,uint32_t(a[1]),uint32_t(a[3])};
                    const bool packed=packedMoe && a[1]<2;
                    r.gpu.dispatch_indirect((packed?r.moePacked:r.moe).at(type),args,r.packed_jobs,12*a[1]);
                    r.gpu.dispatch_indirect((packed?r.moePackedTail:r.moeTail).at(type),args,r.packed_jobs,24576+12*a[1]);
                    if (tinyMoe)
                        r.gpu.dispatch_indirect((packed?r.moePackedTiny:r.moeTiny).at(type),args,r.packed_jobs,24640+12*a[1]);
                } else {
                    // Short batches reuse command zero for triples. The
                    // descriptor stride and scalar fallbacks stay unchanged.
                    const int first = shortRoute && batch==2 ? 2 : 0;
                    for(int g=first;g<4;g++){
                        uint32_t cmd=a[1]*4+g;
                        auto addr=r.packed_jobs.address+144+size_t(cmd)*10*batch*sizeof(Job);
                        if (triplets && g==1 && batch==3) continue;
                        auto &selected = r.expert(type,a[2],triplets && g==0 ? 4 : g);
                        r.gpu.dispatch_indirect(selected,JobsArgs{addr,grid,uint32_t(a[2]),uint32_t(a[3])},
                                                 r.packed_jobs,12*cmd);
                    }
                }
            } else {
                auto &pipeline=r.prompt.at(o.op<10 ? o.op : o.op-4);
                bool flatten=o.op==18 || o.op==20;
                r.gpu.dispatch(pipeline,static_cast<const void*>(a),flatten?o.groups/batch:o.groups,
                               o.op>=17 && !flatten?1:batch);
            }
            if(trace) r.gpu.write_ts(i+1);
        }
        r.gpu.host_barrier();
        r.gpu.submit_wait();
        // Count completed plans, including replays, rather than counting
        // graph construction or individual experts inside a routing layer.
        r.shortRoutes+=shortRoutes;
        r.exactRoutes+=exactRoutes;
        if (record) {
            record->shortRoutes=shortRoutes;
            record->exactRoutes=exactRoutes;
            record->valid=true;
        }
        if(trace) {
            auto ts=r.gpu.read_ts(count+1);
            for(size_t j=0;j<count;++j) {
                unsigned op=ops[j].op;
                fprintf(stderr,"STAMP %u %u %u %.1f\n",op,
                    op==12 || op==13 ? unsigned(ops[j].arg[0]) : 0,unsigned(ops[j].groups),ts[j+1]-ts[j]);
            }
        }
        if(profiling){
            ++profile.tiles;
            profile.dispatch+=std::chrono::duration<double>(Clock::now()-start).count();
        }
        return 0;
    } catch (const std::exception &e) { fprintf(stderr,"%s\n",e.what()); return -1; }
}

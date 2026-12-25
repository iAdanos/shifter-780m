// Standalone verifier check. Build with C++20, -Isrc, src/vk.cpp and -lvulkan.
// Pass the compiled Flash Next shader directory and optional --bench [vocab [tiles [batch]]].
#include "vk.hpp"
#include "flash_repack.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr unsigned maxT=8, guard=64;
constexpr uint32_t canary=0x7fcade31u; // NaN, impossible for this test's finite reference
struct V { uint64_t weights,input,output; uint32_t cols,rows; };
struct H {
    uint64_t weights,input,output,control,indirect;
    uint32_t cols,vocab,rows,batch;
};
static_assert(sizeof(V)==32 && sizeof(H)==56 && sizeof(VkDispatchIndirectCommand)==12);
using Ids=std::array<uint32_t,maxT-1>;
using std::runtime_error;
using std::to_string;
using std::filesystem::path;

struct Shaders {
    vk::Pipeline proof,select,part,finish;
    std::array<vk::Pipeline,maxT+1> verify,tail,three;
    Shaders(vk::Gpu &gpu,const path &dir,uint32_t format) {
        part=gpu.pipeline(dir/"winner.spv",sizeof(H),{0u});
        finish=gpu.pipeline(dir/"winner.spv",sizeof(H),{1u});
        proof=gpu.pipeline(dir/"proof-v1.spv",sizeof(H));
        select=gpu.pipeline(dir/"select-v1.spv",sizeof(H));
        for(unsigned t=1;t<=maxT;t++) {
            verify[t]=gpu.pipeline(dir/"verify.spv",sizeof(V),{format,t});
            if(t >= (format==flash_repack::q6_k ? 5u : 4u))
                three[t]=gpu.pipeline(dir/"verify.spv",sizeof(V),{format,t,3u});
            tail[t]=gpu.pipeline(dir/"tail-v1.spv",sizeof(H),{format,t});
        }
    }
};

// The first logit vector is positive. Two identical rows in different
// pilot tiles win it by construction. The remaining vectors are signed.
void makeRow(uint8_t *p,uint32_t format,unsigned cols,bool planted,std::mt19937 &rng) {
    const bool q6=format==flash_repack::q6_k;
    for(unsigned b=0;b<cols/(q6?256:32);b++,p+=q6?210:34) {
        if(q6) {
            for(unsigned j=0;j<192;j++) p[j]=planted?(j<128?0x11:0xaa):uint8_t(rng());
            for(unsigned j=192;j<208;j++) p[j]=planted?1:uint8_t(int(rng()%17)-8);
        } else {
            for(unsigned j=2;j<34;j++) p[j]=planted?1:uint8_t(rng());
        }
        auto *scale=p+(q6?208:0);
        scale[0]=planted?0:uint8_t(rng());
        scale[1]=planted?0x48:0x20; // fp16 8 vs [1/128,1.25/128)
    }
}

struct Test {
    vk::Gpu &gpu;
    const Shaders &sh;
    unsigned cols,vocab,rows,tiles,pilot;
    vk::Buffer input,output,addresses,control,indirect;
    std::vector<vk::Buffer> weights;
    std::vector<uint32_t> ref;
    uint32_t *out,*ctl,*cmd;
    H h{};
    Ids winners{},losers{};
    std::string desc;
    unsigned cases=0;
    uint64_t liveScores=0,skipped=0;

    Test(vk::Gpu &gpu,const Shaders &s,unsigned format,unsigned k,unsigned n,unsigned r,unsigned p)
      : gpu(gpu),sh(s),cols(k),vocab(n),rows(r),tiles((n+r-1)/r),pilot(p) {
        if(!pilot || pilot>=tiles) throw runtime_error("pilot must leave at least one tail tile");
        input=gpu.alloc_host(size_t(cols)*maxT*4,"input");
        output=gpu.alloc_host((size_t(vocab)*maxT+guard*2)*4,"output");
        addresses=gpu.alloc_host(tiles*8,"tile addresses");
        control=gpu.alloc_host((2066+guard)*4,"control");
        indirect=gpu.alloc_host((3*maxT+guard)*4,"indirect");
        out=static_cast<uint32_t*>(output.map)+guard;
        ctl=static_cast<uint32_t*>(control.map);
        cmd=static_cast<uint32_t*>(indirect.map);
        std::fill_n(ctl,2066+guard,canary);
        std::fill_n(cmd,3*maxT,0u);
        std::fill_n(cmd+3*maxT,guard,canary);
        h={addresses.address,input.address,output.address+guard*4,control.address,indirect.address,
           cols,vocab,rows,0};
        std::mt19937 rng(22831+format);
        for(unsigned i=0;i<cols*maxT;i++)
            static_cast<float*>(input.map)[i]=i<cols?(1+int(rng()%10000))/10001.f:
                                                     (int(rng()%20001)-10000)/10001.f;
        size_t stride=flash_repack::size_bytes(format,cols,1);
        std::vector<uint8_t> raw(rows*stride),packed(rows*stride);
        for(unsigned j=0;j<tiles;j++) {
            const unsigned count=tileRows(j);
            for(unsigned a=0;a<count;a++) {
                const unsigned id=j*rows+a;
                makeRow(raw.data()+a*stride,format,cols,id==rows-1 || id==pilot*rows-1,rng);
            }
            if(!flash_repack::pack(packed.data(),raw.data(),format,cols,count))
                throw runtime_error("cannot repack synthetic matrix");
            weights.push_back(gpu.alloc(count*stride,"packed tile"));
            gpu.upload(weights.back(),0,packed.data(),count*stride);
            static_cast<uint64_t*>(addresses.map)[j]=weights.back().address;
        }
    }
    ~Test() {
        for(auto &b:weights) gpu.free(b);
        for(auto *b:{&input,&output,&addresses,&control,&indirect}) gpu.free(*b);
    }
    unsigned tileRows(unsigned j) const { return std::min(rows,vocab-j*rows); }
    size_t index(unsigned t,unsigned id) const {
        return size_t(id/rows)*rows*h.batch + t*tileRows(id/rows) + id%rows;
    }
    float score(unsigned t,unsigned id) const { return std::bit_cast<float>(ref[index(t,id)]); }
    void clear() { std::fill_n(out-guard,size_t(vocab)*maxT+2*guard,canary); }
    void guards() const {
        auto check=[&](const uint32_t *a,const uint32_t *b,const char *label) {
            if(std::any_of(a,b,[](uint32_t x){return x!=canary;}))
                throw runtime_error(desc+" guard overwritten: "+label);
        };
        check(out-guard,out,"prefix");
        check(out+size_t(vocab)*h.batch,out+size_t(vocab)*maxT+guard,"suffix");
        check(ctl+2066,ctl+2066+guard,"control");
        check(cmd+maxT*3,cmd+maxT*3+guard,"indirect");
    }
    double run(const Ids *ids, bool pairOnly=false) {
        if(ids) {
            ctl[0]=h.batch; ctl[1]=pilot;
            std::copy(ids->begin(),ids->end(),ctl+2);
            ctl[9]=0;
            // Keep the previous indirect table to detect stale dispatches.
        }
        gpu.begin();
        gpu.write_ts(0);
        for(unsigned j=0;j<(ids?pilot:tiles);j++) {
            V v{weights[j].address,h.input,h.output+size_t(j)*rows*h.batch*4,cols,tileRows(j)};
            if (!pairOnly && cols==2560 && sh.three[h.batch].pipeline)
                gpu.dispatch(sh.three[h.batch],v,(v.rows+11)/12);
            else
                gpu.dispatch(sh.verify[h.batch],v,(v.rows+7)/8);
        }
        if(ids) {
            gpu.barrier();
            gpu.dispatch(sh.proof,h,8,h.batch-1);
            gpu.barrier();
            gpu.dispatch(sh.select,h,1);
            gpu.barrier();
            for(unsigned w=1;w<=h.batch;w++)
                gpu.dispatch_indirect(sh.tail[w],h,indirect,12*(w-1));
            gpu.barrier();
            gpu.dispatch(sh.part,h,(rows+127)/128,h.batch);
            gpu.barrier();
            gpu.dispatch(sh.finish,h,1,h.batch);
        }
        gpu.write_ts(1);
        gpu.host_barrier();
        gpu.submit_wait();
        return gpu.read_ts(2)[1]/1000.;
    }
    void reference(unsigned width) {
        h.batch=width;
        desc="reference T="+to_string(width);
        clear(); run(nullptr,true); guards();
        ref.assign(out,out+size_t(vocab)*width);
        for(auto x:ref) if(!std::isfinite(std::bit_cast<float>(x)))
            throw runtime_error(desc+" missing or nonfinite logit");
        for(unsigned t=0;t+1<width;t++) {
            unsigned best=0,worst=0;
            for(unsigned id=1;id<pilot*rows;id++) {
                if(score(t,id)>score(t,best)) best=id;
                if(score(t,id)<score(t,worst)) worst=id;
            }
            if(!(score(t,best)>score(t,worst))) throw runtime_error(desc+" degenerate pilot");
            winners[t]=best; losers[t]=worst;
        }
        if(winners[0]!=rows-1 || score(0,rows-1)!=score(0,pilot*rows-1))
            throw runtime_error(desc+" synthetic winning rows did not tie");
    }
    void check(const std::string &name,const Ids &ids,unsigned expected) {
        desc=name+" T="+to_string(h.batch)+" expected="+to_string(expected);
        unsigned live=h.batch;
        // A strict witness is sufficient. Equality and an unseen candidate
        // never allow pruning. Compute the oracle directly from all pilot scores.
        for(unsigned t=0;t+1<h.batch;t++) {
            if(ids[t]>=pilot*rows) continue;
            for(unsigned id=0;id<pilot*rows;id++) if(score(t,id)>score(t,ids[t])) {
                live=t+1; break;
            }
            if(live<h.batch) break;
        }
        if(live!=expected) throw runtime_error(desc+" invalid test case");
        clear(); run(&ids); guards();
        unsigned used=h.batch;
        for(unsigned t=0;t<live;t++) {
            unsigned best=0;
            for(unsigned id=1;id<vocab;id++) if(score(t,id)>score(t,best)) best=id;
            if(ctl[10+t]!=best) throw runtime_error(desc+" bad greedy winner");
            if(t+1<h.batch && ids[t]!=best) used=std::min(used,t+1);
        }
        if(ctl[9]!=used) throw runtime_error(desc+" bad accepted prefix");
        if(ctl[0]!=live) throw runtime_error(desc+" actual="+to_string(ctl[0]));
        if(ctl[1]!=pilot || !std::equal(ids.begin(),ids.end(),ctl+2))
            throw runtime_error(desc+" draft control mutated");
        for(unsigned w=1;w<=maxT;w++) {
            const auto *c=cmd+3*(w-1);
            if(w==live ? (c[0]!=(rows+7)/8 || c[1]!=tiles-pilot || c[2]!=1)
                       : (c[0] && c[1] && c[2]))
                throw runtime_error(desc+" bad indirect command w="+to_string(w)+" grid="+
                                    to_string(c[0])+","+to_string(c[1])+","+to_string(c[2]));
        }
        for(unsigned t=0;t<h.batch;t++) for(unsigned id=0;id<vocab;id++) {
            auto i=index(t,id);
            bool skip=t>=live && id>=pilot*rows;
            if(out[i]!=(skip?canary:ref[i])) {
                std::fprintf(stderr,"%s t=%u id=%u tile=%u skip=%d actual=%08x expected=%08x\n",
                             desc.c_str(),t,id,id/rows,int(skip),out[i],skip?canary:ref[i]);
                throw runtime_error("output comparison failed");
            }
            if(skip) ++skipped; else ++liveScores;
        }
        ++cases;
    }
    void suite(unsigned width) {
        reference(width);
        auto tie=winners; tie[0]=pilot*rows-1;
        auto unseen=winners; unseen.fill(vocab-1); unseen[0]=pilot*rows;
        check("all pilot maxima",winners,width);
        check("later equal maximum",tie,width);
        check("unseen first and last tail ids",unseen,width);
        check("competing witnesses",losers,1);
        for(unsigned t=0;t+1<width;t++) {
            auto one=winners; one[t]=losers[t];
            check("single mismatch",one,t+1);
            auto late=unseen; late[t]=losers[t];
            check("mismatch among unseen",late,t+1);
        }
    }
    void benchmark(unsigned width) {
        reference(width);
        auto early=winners,late=winners,fallback=winners;
        early[0]=losers[0]; late[width-2]=losers[width-2]; fallback.fill(vocab-1);
        check("bench early",early,1);
        check("bench late",late,width-1);
        check("bench fallback",fallback,width);
        std::array<const Ids*,4> modes{nullptr,&early,&late,&fallback};
        std::array<std::array<double,12>,4> times{};
        for(int r=0;r<12;r++) for(int j=0;j<4;j++) {
            unsigned m=(r+j)%4;
            times[m][r]=run(modes[m]);
        }
        std::array<double,4> med{};
        for(unsigned m=0;m<4;m++) {
            std::sort(times[m].begin(),times[m].end());
            med[m]=(times[m][5]+times[m][6])/2;
        }
        std::printf("bench cols=%u vocab=%u rows=%u tiles=%u pilot=%u T=%u rounds=12 "
                    "gpu_median_us unconditional=%.2f live1=%.2f live%u=%.2f fallback=%.2f\n",
                    cols,vocab,rows,tiles,pilot,width,med[0],med[1],width-1,med[2],med[3]);
    }
};
unsigned parse(const char *arg,unsigned max) {
    char *end=nullptr;
    auto n=std::strtoul(arg,&end,10);
    if(!n || n>max || *end) throw runtime_error("invalid argument "+std::string(arg));
    return unsigned(n);
}
}

int main(int argc,char **argv) try {
    if(argc<2 || argc>6 || (argc>2 && std::string(argv[2])!="--bench"))
        throw runtime_error("usage: flash_head_check build/flash-next [--bench [vocab [pilotTiles [batch]]]]");
    const unsigned vocab=argc>3?parse(argv[3],1000000):248320;
    const unsigned pilot=argc>4?parse(argv[4],128):2;
    const unsigned width=argc>5?parse(argv[5],maxT):6;
    if(width<2) throw runtime_error("batch must be 2..8");
    vk::Gpu gpu;
    for(uint32_t format:{flash_repack::q6_k,flash_repack::q8_0}) {
        std::printf("format=%u device=%s\n",format,gpu.info().name.c_str()); std::fflush(stdout);
        Shaders sh(gpu,argv[1],format);
        {
            constexpr unsigned rows=2051;
            Test test(gpu,sh,format,2560,3*rows+19,rows,2);
            for(unsigned w=2;w<=maxT;w++) test.suite(w);
            std::printf("PASS format=%u T=2..8 cases=%u bitwise=%llu skipped=%llu guards=ok indirect=ok\n",
                         format,test.cases,(unsigned long long)test.liveScores,(unsigned long long)test.skipped);
            std::fflush(stdout);
        }
        if(argc>2) {
            constexpr unsigned cols=2560;
            unsigned rows=(16u<<20)/flash_repack::size_bytes(format,cols,1);
            Test test(gpu,sh,format,cols,vocab,rows,pilot);
            test.benchmark(width);
            std::fflush(stdout);
        }
    }
} catch(const std::exception &e) {
    std::fprintf(stderr,"FAIL %s\n",e.what()); return 1;
}

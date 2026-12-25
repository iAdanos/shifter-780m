// Usage: flash_moe_exact FLASH_NEXT_BUILD_DIR [even rounds 2..40 | --pack-only]
// Preflight every indirect command and BDA before using it. Time one short
// expert layer per submission, including packing, SwiGLU and all barriers.
#include "vk.hpp"
#include "flash_exact.hpp"
#include "ggml_tables.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using U=uint32_t;
using A=uint64_t;
struct Job { A w,x,y; };
struct Pack { A ids,count,desc,gate,up,down,gsize,usize,dsize,x,act,y; };
struct Push { A desc,grid; U k,n; };
struct Activation { A gate,up; U n; };
struct List { U part,width,command,offset; };
static_assert(sizeof(Job)==flash_exact::jobBytes && sizeof(Pack)==96 && sizeof(Push)==24);
constexpr U K=2560, N=640, capacity=80, guard=32, canary=0x7fcade31;
constexpr A prefix=guard*4;

void require(bool ok,const char *reason) {
    if (!ok) throw std::runtime_error(reason);
}

std::vector<List> plan(U batch,bool exact) {
    std::vector<List> result;
    for (U part=0;part<3;part++) {
        if (exact) {
            if (part==1) continue;
            bool down=part==2;
            for (U w=batch;w;--w)
                result.push_back({part,w,flash_exact::command(w,down),flash_exact::list(w,down)});
        } else {
            for (U g=batch==2?2:0;g<4;g++) {
                if (batch==3 && g==1) continue;
                U w=(g==0 && batch<8)?3:8>>g;
                U cmd=part*4+g;
                result.push_back({part,w,cmd*12,144+cmd*batch*10*24});
            }
        }
    }
    return result;
}

U validate(const Pack &p,const U *ids,const U *desc,const std::vector<List> &lists,bool exact) {
    U n=p.count&65535u, groups=0;
    bool seen[3][capacity]{};
    for (auto list:lists) {
        auto cmd=desc+list.command/4;
        bool down=list.part==2;
        U count=cmd[1], w=list.width;
        require(cmd[0]==(down?640u:160u) && cmd[2]==1 && count<=(exact&&!down?2*n:n)/w,
                "invalid indirect dimensions");
        if (down) groups+=count;
        const auto jobs=reinterpret_cast<const Job*>(desc+list.offset/4);
        for (U i=0;i<count*w;i++) {
            U part=exact&&!down ? (i/w)%2 : list.part;
            A base=down?p.y:p.act+part*n*N*4;
            A step=down?K*4:N*4;
            auto [weight,x,y]=jobs[i];
            require(y>=base && y-base<n*step && (y-base)%step==0,"invalid scatter");
            U j=(y-base)/step;
            require(!seen[part][j],"duplicate scatter");
            seen[part][j]=true;
            A target=part==0?p.gate+ids[j]*p.gsize:part==1?p.up+ids[j]*p.usize:p.down+ids[j]*p.dsize;
            require(weight==target && weight==jobs[i-i%w].w,"wrong expert group");
            require(x==(down?p.act+j*N*4:p.x+(j/10)*K*4),"invalid activation");
        }
    }
    for (auto &row:seen) require(std::all_of(row,row+n,[](bool b){return b;}),"missing job");
    if (exact) {
        U hist[512]{}, expected=0;
        for (U i=0;i<n;++i) hist[ids[i]]++;
        for (U v:hist) expected+=(v+n/10-1)/(n/10);
        require(groups==expected,"redundant expert reads");
        for (U w=n/10+1;w<=8;w++)
            for (bool down:{false,true})
                require(!desc[flash_exact::command(w,down)/4+1],"stale command");
    }
    return groups;
}

double median(std::vector<double> series) {
    std::sort(series.begin(),series.end());
    return (series[(series.size()-1)/2]+series[series.size()/2])*0.5;
}
}

int main(int argc,char **argv) try {
    require(argc==2 || argc==3,"usage: flash_moe_exact FLASH_NEXT_BUILD_DIR [rounds | --pack-only]");
    const bool packOnly=argc==3 && std::strcmp(argv[2],"--pack-only")==0;
    int rounds=argc==3 && !packOnly?std::atoi(argv[2]):6;
    require(rounds>=2 && rounds<=40 && !(rounds%2),"expected even rounds 2..40");
    const std::filesystem::path dir=argv[1];
    vk::Gpu gpu(true);
    vk::Pipeline pack[]={gpu.pipeline(dir/"pack.spv",96,{2}),gpu.pipeline(dir/"exact-v1.spv",96)};
    auto ids=gpu.alloc_host(capacity*4,"route IDs");
    auto desc=gpu.alloc_host(flash_exact::bytes+prefix*2,"indirect commands and jobs");
    auto routes=static_cast<U*>(ids.map);
    auto table=static_cast<U*>(desc.map)+guard;
    auto swiglu=packOnly?vk::Pipeline{}:gpu.pipeline(dir/"swiglu.spv",sizeof(Activation));
    // Packing only writes addresses, so no weight allocations are needed for that test.
    auto data=[&](size_t bytes,const char *label){return gpu.alloc_host(packOnly?16:bytes,label);};
    auto weights=data(capacity*(2*N*10*98+K*440),"expert weights");
    auto grid=data(8192,"IQ grids");
    auto x=data(8*K*4,"inputs");
    auto act=data((capacity*N*2+2*guard)*4,"gate and up");
    auto y=data((capacity*K+2*guard)*4,"down");
    std::mt19937 rng(23651);
    if (!packOnly) for (U i=0;i<8*K;i++) static_cast<float*>(x.map)[i]=(int(rng()%20001)-10000)*0.00005f;
    U cases=0;
    if (!packOnly) puts("iq,down,batch,routing,baseline_groups,exact_groups,rounds,bitwise_words,base_us,exact_us,gain_pct");
    for (auto [iq,d]:std::array<std::pair<U,U>,3>{{{22,20},{18,42},{16,6}}}) {
        U block=iq==22?82:iq==18?98:66, dn=d==6?22:18;
        A gateBytes=N*10*block, downBytes=K*dn*(d==42?10:20);
        A plane=capacity*gateBytes;
        vk::Pipeline pipes[2][9];
        if (!packOnly) {
            for (U i=0;i<(iq==22?1024u:256u);++i) {
                A code=iq==22?ggml_tables::iq2s_grid[i]:iq==18?ggml_tables::iq3xxs_grid[i]:ggml_tables::iq2xxs_grid[i];
                static_cast<A*>(grid.map)[i]=code;
                if (iq==18) for (U j=0;j<4;j++)
                    static_cast<uint16_t*>(grid.map)[1024+i*4+j]=std::bit_cast<uint16_t>(_Float16(uint8_t(code>>(j*8))));
            }
            auto fill=[&](A start,A size,U stride) {
                for (A off=start;off<start+size;off+=stride) {
                    auto ptr=static_cast<uint16_t*>(weights.map)+off/2;
                    ptr[0]=0x1000+rng()%0x1400;
                    for (U j=1;j<stride/2;j++) ptr[j]=rng();
                }
            };
            fill(0,2*plane,block);
            fill(2*plane,capacity*downBytes,dn);
            for (U w=1;w<=8;w++) {
                const char *shader=w>1?"iq.spv":iq==22?"iq-single-pairs.spv":"iq-single.spv";
                pipes[0][w]=gpu.pipeline(dir/shader,sizeof(Push),{iq,w,U(iq==18)});
                pipes[1][w]=gpu.pipeline(dir/(w==1?"down-single.spv":"down.spv"),sizeof(Push),{d,w});
            }
        }
        for (U b=2;b<=8;b++) for (std::string mode:{"mixed","same","unique","duplicate","partial"}) {
            if (!packOnly && mode=="partial") continue;
            if (!packOnly && mode=="duplicate" && b!=8) continue;
            U jobs=b*10;
            for (U t=0;t<b;t++) {
                for (U r=0;r<10;r++) {
                    U group=r<2?0:r<6?t/(r+1):r==6?t/2:t;
                    if (mode=="same") group=0;
                    if (mode=="unique") group=t;
                    routes[10*t+r]=mode=="duplicate"?0:10*group+r;
                    // Excess and partial repeated groups at the last ID.
                    if (mode=="partial" && (r<3 || (t==0 && r==3))) routes[10*t+r]=511;
                }
                std::shuffle(routes+10*t,routes+10*t+10,rng);
            }
            Pack p{ids.address,jobs+(15u<<16),desc.address+prefix,weights.address,weights.address+plane,
                   weights.address+2*plane,gateBytes,gateBytes,downBytes,x.address,act.address+prefix,y.address+prefix};
            std::vector<List> lists[]={plan(b,false),plan(b,true)};
            U reads[2]{};
            auto resetDesc=[&](){std::fill_n(table-guard,desc.size/4,canary);};
            auto checkDesc=[&](bool exact){
                U end=exact?flash_exact::bytes/4:(144+12*jobs*24)/4;
                for (U j=0;j<guard;j++)
                    require(table[int(j)-int(guard)]==canary && table[end+j]==canary,"descriptor guard");
            };
            for (U m:{0u,1u}) {
                resetDesc();
                gpu.begin();
                gpu.dispatch(pack[m],p,1);
                gpu.host_barrier();
                gpu.submit_wait();
                checkDesc(m);
                reads[m]=validate(p,routes,table,lists[m],m);
            }
            ++cases;
            if (packOnly) continue;
            std::vector<U> reference;
            std::vector<double> samples[2];
            auto run=[&](U m,bool warm) {
                resetDesc();
                for (auto buf:{&act,&y}) std::fill_n(static_cast<U*>(buf->map),buf->size/4,canary);
                gpu.begin();
                gpu.write_ts(0);
                gpu.dispatch(pack[m],p,1);
                gpu.barrier();
                bool activated=false;
                for (auto list:lists[m]) {
                    bool down=list.part==2;
                    if (down && !activated) {
                        gpu.barrier();
                        // Warm-up checks raw gate and up before either is overwritten.
                        if (!warm) {
                            gpu.dispatch(swiglu,Activation{p.act,p.act+jobs*N*4,jobs*N},50,b);
                            gpu.barrier();
                        }
                        activated=true;
                    }
                    Push args{p.desc+list.offset,grid.address,down?N:K,down?K:N};
                    gpu.dispatch_indirect(pipes[down][list.width],args,desc,prefix+list.command);
                }
                gpu.barrier();
                gpu.write_ts(1);
                gpu.host_barrier();
                gpu.submit_wait();
                if (!warm) samples[m].push_back(gpu.read_ts(2)[1]*0.001);
                checkDesc(m);
                std::vector<U> output;
                for (auto buf:{&act,&y}) {
                    U n=jobs*(buf==&act?N*2:K);
                    auto ptr=static_cast<U*>(buf->map)+guard;
                    for (U j=0;j<guard;j++)
                        require(ptr[int(j)-int(guard)]==canary && ptr[n+j]==canary,"output guard");
                    for (U j=0;j<n;j++)
                        require(std::isfinite(std::bit_cast<float>(ptr[j])),"nonfinite or missing output");
                    output.insert(output.end(),ptr,ptr+n);
                }
                if (reference.empty()) reference=output;
                if (reference!=output) {
                    fprintf(stderr,"mismatch iq=%u down=%u batch=%u routing=%s mode=%u word=%zu\n",
                        iq,d,b,mode.c_str(),m,size_t(std::mismatch(reference.begin(),reference.end(),output.begin()).first-reference.begin()));
                    throw std::runtime_error("bitwise mismatch");
                }
            };
            run(0,true);
            run(1,true);
            reference.clear();
            for (int i=0;i<rounds;i++) {
                run(i%2,false);
                run(1-i%2,false);
            }
            double a=median(samples[0]),z=median(samples[1]);
            require(a>0 && z>0,"invalid timestamp");
            printf("%u,%u,%u,%s,%u,%u,%d,%zu,%.3f,%.3f,%.3f\n",iq,d,b,mode.c_str(),reads[0],reads[1],
                   rounds,reference.size(),a,z,100*(a/z-1));
            fflush(stdout);
        }
        if (packOnly) break;
    }
    for (auto buf:{&weights,&grid,&x,&act,&y,&ids,&desc}) gpu.free(*buf);
    fprintf(stderr,"PASS %u %s cases, commands, addresses and guards\n",cases,packOnly?"packing":"bitwise MoE");
} catch (const std::exception &e) {
    fprintf(stderr,"FAIL %s\n",e.what());
    return 1;
}

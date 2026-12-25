// Usage: flash_moe_pack FLASH_SHADER_DIR. Include pack and routing in timings.
#include "vk.hpp"
#include "ggml_tables.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <vector>

using U=uint32_t;
struct Pack { uint64_t x,y; U groups,pad; };
struct Group { uint64_t ids,count,desc,gate,up,down,gateSize,upSize,downSize,x,act,out; };
struct Moe { uint64_t jobs,grid; U proj,rows; };
int main(int argc,char **argv) {
    if(argc!=2) return 2;
    const std::filesystem::path dir(argv[1]);
    vk::Gpu gpu(true);
    if(!gpu.info().cooperativeMatrix) return 77;
    std::mt19937 rng(17381);
    constexpr U T=129,K=2560,N=640,E=22,jobs=T*10,guard=64;
    constexpr U words=2*jobs*N+2*guard,sentinel=0x7fc0dead;
    auto ids=gpu.alloc_host(jobs*4,"ids");
    auto desc=gpu.alloc_host(65536,"routes");
    auto w=gpu.alloc_host(2*E*N*10*98,"expert weights");
    auto x=gpu.alloc_host(T*K*4,"X");
    auto half=gpu.alloc_host(T*K*2,"X half");
    auto out=gpu.alloc_host(words*4,"gate/up");
    auto grid=gpu.alloc_host(1024*8,"IQ table");
    auto y=static_cast<U*>(out.map);
    std::vector<U> ref(words);
    for(U i=0;i<T*K;i++)
        static_cast<float*>(x.map)[i]=(int(rng()%65536)-32768)*0.000022f;
    // 65, 64, 32, 31 and 33 assignments exercise both indirect lists.
    for(U t=0;t<T;t++) for(U j=0;j<10;j++) {
        U expert=t<65 ? j : j+10;
        if(t>=97 && j==0) expert=20;
        if(t>=96 && j==1) expert=21;
        static_cast<U*>(ids.map)[10*t+j]=expert;
    }
    auto pack=gpu.pipeline(dir/"pack-x.spv",sizeof(Pack));
    auto group=gpu.pipeline(dir/"group.spv",sizeof(Group),{64});
    for(U fmt:{16u,18u,22u}) {
        U block=fmt==16?66:fmt==18?98:82;
        U bytes=N*10*block;
        for(U i=0;i<2*E*N*10;i++) {
            auto b=static_cast<uint8_t*>(w.map)+i*block;
            uint16_t scale=0x0800+rng()%0x1800;
            std::memcpy(b,&scale,2);
            for(U j=2;j<block;j++) b[j]=rng();
        }
        for(U i=0;i<(fmt==22?1024u:256u);i++)
            static_cast<uint64_t*>(grid.map)[i]=fmt==22 ? ggml_tables::iq2s_grid[i] :
                fmt==16 ? ggml_tables::iq2xxs_grid[i] : ggml_tables::iq3xxs_grid[i];
        vk::Pipeline wide[2],tail[2];
        for(U mode:{0u,1u}) {
            wide[mode]=gpu.pipeline(dir/"moe.spv",sizeof(Moe),{fmt,64,0,mode});
            tail[mode]=gpu.pipeline(dir/"moe.spv",sizeof(Moe),{fmt,32,2048,mode});
        }
        for(U mode:{0u,1u,1u,0u}) {
            std::fill_n(y,words,sentinel);
            Group g{ids.address,jobs,desc.address,w.address,w.address+E*bytes,0,
                    bytes,bytes,0,mode?half.address:x.address,out.address+4*guard,0};
            gpu.begin();
            gpu.write_ts(0);
            if(mode) gpu.dispatch(pack,Pack{x.address,half.address,T*K/8,0},(T*K/8+127)/128);
            gpu.dispatch(group,g,1);
            gpu.barrier();
            for(U proj:{0u,1u}) {
                Moe p{desc.address,grid.address,proj,N};
                gpu.dispatch_indirect(wide[mode],p,desc,12*proj);
                gpu.dispatch_indirect(tail[mode],p,desc,24576+12*proj);
            }
            gpu.barrier();
            gpu.write_ts(1);
            gpu.host_barrier();
            gpu.submit_wait();
            for(U i=0;i<words;i++) {
                bool valid=i>=guard && i<words-guard;
                if((valid ? !std::isfinite(std::bit_cast<float>(y[i])) : y[i]!=sentinel) ||
                   (mode && y[i]!=ref[i])) {
                    std::fprintf(stderr,"fmt=%u mode=%u word=%u ref=%08x actual=%08x\n",fmt,mode,i,ref[i],y[i]);
                    return 1;
                }
            }
            if(!mode) std::copy_n(y,words,ref.begin());
            std::printf("fmt=%u pack=%u us=%.3f\n",fmt,mode,gpu.read_ts(2).at(1)*.001);
        }
    }
    for(auto buf:{&ids,&desc,&w,&x,&half,&out,&grid}) gpu.free(*buf);
}

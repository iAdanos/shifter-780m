#include "vk.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>
namespace {
struct Route {uint64_t logits,weights,ids,tail[9]{};};
struct Pack {uint64_t ids,count,desc,gate,up,down,gateSize,upSize,downSize,x,act,output;};
struct Job {uint64_t w,x,y;};
static_assert(sizeof(Route)==96 && sizeof(Pack)==96 && sizeof(Job)==24);
void check(bool ok, const char* message) {
    if(!ok) throw std::runtime_error(message);
}
}
int main() try {
    vk::Gpu gpu;
    auto oldRoute=gpu.pipeline("decode.spv",96,{8,1});
    auto newRoute=gpu.pipeline("router.spv",96,{1});
    auto oldPack=gpu.pipeline("pack.spv",96,{0});
    auto newPack=gpu.pipeline("pack.spv",96,{2});
    const unsigned maxRows=4096, maxJobs=maxRows*10;
    auto logits=gpu.alloc_host(maxRows*512*4,"logits");
    auto weights=gpu.alloc_host(maxJobs*4+32,"weights");
    auto ids=gpu.alloc_host(maxJobs*4+32,"ids");
    auto desc=gpu.alloc_host(144+maxJobs*12*sizeof(Job)+32,"packed");
    std::mt19937 rng(831);
    float* src=(float*)logits.map;
    unsigned *out=(unsigned*)ids.map, *w=(unsigned*)weights.map;
    unsigned *cmd=(unsigned*)desc.map;
    auto *jobs=(Job*)(cmd+36);
    int cases=0;
    for(unsigned b : {2,3,4,5,6,7,8,16,25,26,64,127,128,512,4096}) {
        for(int variant=0;variant<4;variant++) {
            const unsigned n=b*10;
            const unsigned mask=variant==0?0:variant==1?3:7;
            for(unsigned i=0;i<512*b;i++) {
                src[i]=variant==0?0.f:variant==1?float(int(rng()%24)-12):variant==2?
                     float(int(rng()%1024)-512)/64.f:
                     i%257==0?NAN:(i%11==0?-INFINITY:float(int(rng()%131072)-65536)/512.f);
            }
            Route r{logits.address,weights.address,ids.address};
            Pack p{ids.address,n|(mask<<16),desc.address,1,2,3,23,29,31,11,12,13};
            std::vector<unsigned> reference, refWeights;
            for (int pass=0;pass<2;pass++) {
                std::memset(out,0xff,n*4+32);std::memset(w,0xff,n*4+32);
                std::memset(cmd,0xff,144+n*12*sizeof(Job)+32);
                gpu.begin();gpu.dispatch(pass?newRoute:oldRoute,r,1,b);
                gpu.barrier();gpu.dispatch(pass?newPack:oldPack,p,1);
                gpu.host_barrier();gpu.submit_wait();
                if(!pass) {
                    reference.assign(out,out+n);refWeights.assign(w,w+n);
                    for(unsigned t=0;t<b;t++) {
                        std::array<unsigned,512> rank{};
                        std::iota(rank.begin(),rank.end(),0);
                        auto score=[&](unsigned i){float x=src[512*t+i];return std::isnan(x)?-INFINITY:x;};
                        std::partial_sort(rank.begin(),rank.begin()+10,rank.end(),[&](unsigned i,unsigned j){
                            return score(i)>score(j)||(score(i)==score(j) && i<j);
                        });
                        if(!std::equal(rank.begin(),rank.begin()+10,out+t*10)){
                            std::fprintf(stderr,"row count=%u case=%u t=%u, expected",b,variant,t);
                            for(int i=0;i<10;i++) std::fprintf(stderr," %u",rank[i]);
                            std::fprintf(stderr,", got");
                            for(int i=0;i<10;i++) std::fprintf(stderr," %u",out[t*10+i]);
                            std::fprintf(stderr,"\n");
                            throw std::runtime_error("incorrect reference rank");
                        }
                    }
                } else {
                    check(std::equal(reference.begin(),reference.end(),out),"route IDs differ");
                    if(!std::equal(refWeights.begin(),refWeights.end(),w)) {
                        unsigned i=0;while(i<n && refWeights[i]==w[i])i++;
                        std::fprintf(stderr,"row count=%u case=%u slot=%u weights=%08x vs %08x\n",b,variant,i,refWeights[i],w[i]);
                        throw std::runtime_error("route weights differ");
                    }
                }
                for(unsigned j=0;j<8;j++)
                    check(out[n+j]==~0u&&w[n+j]==~0u&&cmd[36+n*72+j]==~0u,"overrun");
                for(unsigned proj=0;proj<3;proj++) {
                    std::vector<int> seen(n);
                    for(unsigned g=0;g<4;g++) {
                        const unsigned span=pass && g==0 && b>=3 && b<8 ? 3u : 8u>>g;
                        const unsigned k=4*proj+g, width=(mask>>proj)&1?span:1;
                        unsigned count=cmd[k*3+1]*width;
                        if(pass && span>b) check(!count,"unsubmitted group must be empty");
                        check(count<=n && cmd[k*3]==(proj==2?640:160) && cmd[k*3+2]==1,"bad dispatch");
                        for(unsigned z=0;z<count;z++) {
                            Job a=jobs[k*n+z];
                            check(a.w==jobs[k*n+z-z%width].w,"mixed expert group");
                            unsigned i=proj==2?(a.y-p.output)/10240:(a.y-p.act)/2560-proj*n;
                            check(i<n && seen[i]++==0,"missing destination");
                            check(a.w==proj+1+out[i]*(proj==0?23:proj==1?29:31),"wrong expert");
                            check(a.x==(proj==2?p.act+i*2560:p.x+i/10*10240),"wrong input");
                            check(a.y==(proj==2?p.output+i*10240:p.act+(i+proj*n)*2560),"wrong output");
                        }
                    }
                    check(std::count(seen.begin(),seen.end(),1)==n,"unrouted destination");
                }
            }
            ++cases;
        }
    }
    std::printf("PASS %d router+pack cases. Exact IDs, weights, scatter, guards, 2..4096 rows, device %s\n",cases,gpu.info().name.c_str());
    gpu.free(desc);gpu.free(ids);gpu.free(weights);gpu.free(logits);
} catch(const std::exception& e){std::fprintf(stderr,"FAIL %s\n",e.what());return 1;}

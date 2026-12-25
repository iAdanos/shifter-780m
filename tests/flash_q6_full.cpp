// Pass the Flash Next shader directory and optional even timing round count.
#include "vk.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using U=uint32_t;
struct Args {uint64_t w,x,y;U k,n;};
struct Variant {
    std::string name;
    U rows;
    vk::Pipeline pipe;
    std::vector<double> times;
};
int main(int argc,char **argv) try {
    if (argc != 2 && argc != 3) return 2;
    const std::filesystem::path dir(argv[1]);
    int rounds=argc>2 ? std::atoi(argv[2]):2;
    if(rounds<2 || rounds>60 || rounds%2) throw std::runtime_error("expected even rounds 2..60");
    vk::Gpu gpu(true);
    constexpr U guard=64,maxT=8,maxK=6144,maxN=12288;
    auto x=gpu.alloc_host(4*maxK*maxT,"inputs");
    auto w=gpu.alloc_host(40u<<20,"weights");
    auto out=gpu.alloc_host((maxN*maxT+2*guard)*4,"output");
    auto y=static_cast<U*>(out.map);
    std::mt19937 rng(521078);
    for(U j=0;j<maxK*maxT;j++) static_cast<float*>(x.map)[j]=float(int(rng()%65536)-32768)/65536.f;
    std::vector<U> refY(maxN*maxT+2*guard);
    puts("fmt,width,k,n,variant,rows,bits,rounds,median_us,gain_pct");
    for(U fmt:{14u,8u}) for(U width=1;width<=maxT;width++) {
        struct Shape{U k,n;};
        std::vector<Shape> shapes{{2560,49},{2560,512},{2560,640},{2560,2560},
                                  {2560,6144},{2560,10240},{2560,12288}};
        if(width>1) shapes.insert(shapes.end(),{{512,1},{6144,641},{6144,2560}});
        U currentRows=0;
        std::vector<Variant> v;
        for(auto [k,n]:shapes) {
            U rows=(k==2560 && width>=(fmt==14?5u:4u)) ? 3u : 2u;
            if(rows!=currentRows) {
                currentRows=rows;
                v={{"verify",rows},{width==1?"verify-q6-full":"verify-wave8",rows}};
                v[0].pipe=gpu.pipeline(dir/"verify.spv",sizeof(Args),{fmt,width,rows});
                v[1].pipe=width==1 ?
                    gpu.pipeline(dir/"verify-q6-full.spv",sizeof(Args),{fmt,width,rows}) :
                    gpu.pipeline(dir/"verify-wide.spv",sizeof(Args),{fmt,width,rows});
            }
            for(auto &var:v) var.times.clear();
            const U size=width*n, chunks=(k/512)*n, offset=(fmt==8?512:416)*chunks;
            for(U j=0;j<offset/4;j++) static_cast<U*>(w.map)[j]=rng();
            uint16_t *d=reinterpret_cast<uint16_t*>(static_cast<unsigned char*>(w.map)+offset);
            for(U j=0;j<(fmt==8?16u:2u)*chunks;j++) d[j]=0x1000u+rng()%0x1800;
            Args p{w.address,x.address,out.address+4*guard,k,n};
            auto run=[&](Variant &var,bool warm){
                constexpr U sentinel=0x7fc0dead;
                std::fill_n(y,size+2*guard,sentinel);
                gpu.begin();
                gpu.write_ts(0);
                U tile=(&var==&v[1] && width>1 ? 8u:4u)*var.rows;
                gpu.dispatch(var.pipe,p,(n+tile-1)/tile);
                gpu.barrier();
                gpu.write_ts(1);
                gpu.host_barrier();
                gpu.submit_wait();
                double us=gpu.read_ts(2).at(1)*.001;
                if(!warm) var.times.push_back(us);
                if(&var==&v[0] && warm) {
                    for(U j=0;j<size+2*guard;j++) {
                        bool valid=j>=guard && j<size+guard;
                        if(valid ? !std::isfinite(std::bit_cast<float>(y[j])) : y[j]!=sentinel)
                            throw std::runtime_error("invalid reference");
                    }
                    memcpy(refY.data(),y,(size+2*guard)*4);
                } else if(memcmp(refY.data(),y,(size+2*guard)*4)) {
                    U j=0; while(refY[j]==y[j]) ++j;
                    fprintf(stderr,"mismatch fmt=%u width=%u k=%u n=%u variant=%s rows=%u word=%u ref=%08x actual=%08x\n",
                        fmt,width,k,n,var.name.c_str(),var.rows,j,refY[j],y[j]);
                    throw std::runtime_error("not exact");
                }
            };
            std::vector<Variant*> active{&v[0], &v[1]};
            for(auto *pv:active) run(*pv,true);
            for(int i=0;i<rounds;i++) for(unsigned j=0;j<active.size();j++)
                run(*active[((i%2 ? active.size()-1-j:j)+i/2)%active.size()],false);
            double base=0;
            for(auto *pv:active) {
                auto &var=*pv;auto &t=var.times;
                std::sort(t.begin(),t.end());
                double us=(t[rounds/2-1]+t[rounds/2])*.5;
                if(!base) base=us;
                printf("%u,%u,%u,%u,%s,%u,exact,%u,%.3f,%.3f\n",fmt,width,k,n,var.name.c_str(),var.rows,rounds,us,100*(base/us-1));
            }
            fflush(stdout);
        }
    }
    for(auto *buf:{&x,&w,&out}) gpu.free(*buf);
    return 0;
} catch(const std::exception &e) {
    fprintf(stderr,"%s\n",e.what());return 1;
}

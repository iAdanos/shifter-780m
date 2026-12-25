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
struct Args {uint64_t state,x,bias,decay,batch,alpha,beta,out,log,control,j,k;};
struct Variant {
    std::string name;
    U width;
    vk::Pipeline pipe;
    std::vector<double> times;
};
int main(int argc,char **argv) try {
    if (argc != 2 && argc != 3) return 2;
    const std::filesystem::path dir(argv[1]);
    int rounds=argc>2 ? std::atoi(argv[2]):2;
    if(rounds<2 || rounds>60 || rounds%2) throw std::runtime_error("expected even rounds 2..60");
    vk::Gpu gpu(true);
    constexpr U guard=64,maxT=4096,rows=1536,sw=rows*128*4,ow=6144;
    auto alloc=[&](size_t n){return gpu.alloc_host(n*4,"GDN words");};
    auto x=alloc(10240*maxT), bias=alloc(48), decay=alloc(48), alpha=alloc(48*maxT), beta=alloc(48*maxT);
    auto state=alloc(sw+2*guard),out=alloc(ow*maxT+2*guard);
    auto s=static_cast<U*>(state.map), y=static_cast<U*>(out.map);
    std::mt19937 rng(521078);
    auto fill=[&](float *data,U n,float lo,float hi){
        for(U j=0;j<n;j++) data[j]=lo+(hi-lo)*(float(int(rng()%65536))/65535.f);
    };
    fill(static_cast<float*>(x.map),10240*maxT,-.095f,.095f);
    fill(static_cast<float*>(bias.map),48,-.2f,.2f);
    fill(static_cast<float*>(decay.map),48,-.2f,-.01f);
    fill(static_cast<float*>(alpha.map),48*maxT,-.2f,.2f);
    fill(static_cast<float*>(beta.map),48*maxT,-.2f,.2f);
    std::vector<float> initial(sw);
    fill(initial.data(),sw,-.02f,.02f);
    std::vector<U> refS(sw+2*guard),refY(ow*maxT+2*guard);
    std::vector<Variant> v{{"gdn",1},{"gdn-lds8",8}};
    for(auto &var:v) var.pipe=gpu.pipeline(dir/(var.name+".spv"),sizeof(Args));
    puts("batch,variant,groups,bits,rounds,median_us,gain_pct");
    for(U batch:{32,33,63,128,512,1728,4096}) {
        U size=ow*batch;
        Args p{state.address+guard*4,x.address,bias.address,decay.address,batch,alpha.address,beta.address,
               out.address+guard*4,0,0,0,0};
        auto run=[&](Variant &var,bool warm){
            constexpr U sentinel=0x7fc0dead;
            if(warm) {
                std::fill_n(s,sw+2*guard,sentinel);
                std::fill_n(y,size+2*guard,sentinel);
            }
            memcpy(s+guard,initial.data(),sw*4);
            gpu.begin();
            gpu.write_ts(0);
            gpu.dispatch(var.pipe,p,rows/var.width);
            gpu.barrier();
            gpu.write_ts(1);
            gpu.host_barrier();
            gpu.submit_wait();
            double us=gpu.read_ts(2).at(1)*.001;
            if(!warm) {
                var.times.push_back(us);
                return;
            }
            auto check=[&](U *actual,U len,U *ref,const char *field) {
                if(&var==&v[0]) {
                    for(U j=0;j<len+2*guard;j++) {
                        bool valid=j>=guard && j<len+guard;
                        if(valid ? !std::isfinite(std::bit_cast<float>(actual[j])) : actual[j]!=sentinel)
                            throw std::runtime_error(std::string("invalid base ")+field);
                    }
                    memcpy(ref,actual,(len+2*guard)*4);
                } else if(memcmp(ref,actual,(len+2*guard)*4)) {
                    U j=0; while(ref[j]==actual[j]) ++j;
                    fprintf(stderr,"mismatch batch=%u variant=%s field=%s word=%u ref=%08x actual=%08x\n",
                        batch,var.name.c_str(),field,j,ref[j],actual[j]);
                    throw std::runtime_error("GDN not exact");
                }
            };
            check(s,sw,refS.data(),"state");
            check(y,size,refY.data(),"output");
        };
        for(auto &var:v) {var.times.clear();run(var,true);}
        if(batch<128) continue;
        for(int i=0;i<rounds;i++) for(unsigned j=0;j<v.size();j++)
            run(v[((i%2 ? v.size()-1-j:j)+i/2)%v.size()],false);
        double base=0;
        for(auto &var:v) {
            auto &t=var.times;
            std::sort(t.begin(),t.end());
            double us=(t[rounds/2-1]+t[rounds/2])*.5;
            if(!base) base=us;
            printf("%u,%s,%u,exact,%u,%.3f,%.3f\n",batch,var.name.c_str(),rows/var.width,rounds,us,100*(base/us-1));
        }
        fflush(stdout);
    }
    for(auto *buf:{&x,&bias,&decay,&alpha,&beta,&state,&out}) gpu.free(*buf);
    return 0;
} catch(const std::exception &e) {
    fprintf(stderr,"%s\n",e.what());return 1;
}

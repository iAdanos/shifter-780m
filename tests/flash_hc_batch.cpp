#include "../src/vk.hpp"
#include "../src/flash_repack.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

struct Mix { uint64_t weights, lo, norm, out; };
struct Projection { uint64_t weights, input, output; uint32_t cols, rows; };
struct Decode { uint64_t a,b,c,d,e,f,g,h,i,j,k,l; };

int main(int argc, char **argv) try {
    if (argc != 7) throw std::runtime_error("usage: flash_hc_batch hc_up.spv q8.spv repack.spv decode.spv verify4.spv gemv.spv");
    vk::Gpu gpu;
    constexpr unsigned cols=320, rows=10240, tokens=8, channels=2560;
    const size_t bytes=flash_repack::size_bytes(8,cols,rows);
    auto weights=gpu.alloc_host(bytes,"original Q8"), packed=gpu.alloc_host(bytes,"packed Q8");
    auto lo=gpu.alloc_host(tokens*cols*4,"lo"), norm=gpu.alloc_host(tokens*rows*4,"norm");
    auto out=gpu.alloc_host((tokens*channels+8)*4,"out");
    auto gate=gpu.alloc_host(tokens*rows*4,"gate");
    auto decode=gpu.pipeline(argv[4],sizeof(Decode),{2,1});
    std::mt19937 rng(22831);
    auto *w=static_cast<uint8_t *>(weights.map);
    for (size_t block=0;block<bytes/34;++block) {
        w[block*34]=uint8_t(rng()); w[block*34+1]=0x1a+rng()%8;
        for (unsigned j=0;j<32;++j) w[block*34+2+j]=uint8_t(rng());
    }
    if (!flash_repack::pack(packed.map,weights.map,8,cols,rows)) throw std::runtime_error("pack failed");
    for (unsigned i=0;i<tokens*cols;++i) static_cast<float *>(lo.map)[i]=float(int(rng()%2049)-1024)/901.3f;
    for (unsigned i=0;i<tokens*rows;++i) static_cast<float *>(norm.map)[i]=float(int(rng()%2049)-1024)/901.3f;
    auto *result=static_cast<uint32_t *>(out.map);
    for (unsigned repacked=0;repacked<2;++repacked) {
        auto single=gpu.pipeline(argv[1],sizeof(Mix),{repacked,1});
        for (unsigned width=2;width<=8;++width) {
            auto batched=gpu.pipeline(argv[1],sizeof(Mix),{repacked,width});
            const bool tile=width==4 || width==8;
            auto projection=gpu.pipeline(argv[width==8?6:width==4?5:repacked?3:2], sizeof(Projection), {8,tile || repacked?width:1});
            Mix args{repacked?packed.address:weights.address,lo.address,norm.address,out.address};
            auto run=[&](unsigned mode,int reps=1) {
                gpu.begin();
                gpu.write_ts(0);
                for (int rep=0;rep<reps;++rep) {
                    if (mode==1) {
                        gpu.dispatch(batched,args,640);
                    } else if (mode==0) {
                        for (unsigned t=0;t<width;++t)
                            gpu.dispatch(single,Mix{args.weights,args.lo+t*cols*4,args.norm+t*rows*4,
                                                    args.out+t*channels*4},640);
                    } else {
                        gpu.dispatch(projection,Projection{tile?weights.address:args.weights,
                                                           args.lo,gate.address,cols,rows},
                                     (rows+3)/4,tile || repacked?1:width);
                        gpu.barrier();
                        gpu.dispatch(decode,Decode{args.norm,gate.address,args.out,0,0,0,0,0,0,0,0,0},20,width);
                    }
                    gpu.barrier();
                }
                gpu.write_ts(1);
                gpu.host_barrier();
                gpu.submit_wait();
                return gpu.read_ts(2)[1]/(1000.*reps);
            };
            std::fill(result,result+tokens*channels+8,0xdeadbeefu);
            run(0);
            std::vector<uint32_t> reference(result,result+width*channels);
            std::fill(result,result+tokens*channels+8,0xdeadbeefu);
            run(1);
            for (unsigned i=0;i<width*channels;++i) if(result[i]!=reference[i]) {
                std::fprintf(stderr,"mismatch packed=%u width=%u index=%u %08x %08x\n",repacked,width,i,reference[i],result[i]);
                throw std::runtime_error("batch differs from width 1");
            }
            for (unsigned i=width*channels;i<tokens*channels+8;++i)
                if(result[i]!=0xdeadbeefu) throw std::runtime_error("output overrun");
            // Actual unfused short-batch path: projection, barrier, gated mix.
            std::fill(result,result+tokens*channels+8,0xdeadbeefu);
            run(2);
            for(unsigned i=0;i<width*channels;++i) if(result[i]!=reference[i]) {
                std::fprintf(stderr,"unfused mismatch packed=%u width=%u index=%u %08x %08x\n",repacked,width,i,reference[i],result[i]);
                throw std::runtime_error("fused differs from unfused projection and mix");
            }
            std::vector<double> times[3];
            for(int j=0;j<7;j++)for(int k=0;k<3;k++) {
                int mode=(j+k)%3;
                times[mode].push_back(run(mode,12));
            }
            for(auto &v:times)std::sort(v.begin(),v.end());
            std::printf("PASS packed=%u width=%u separate=%.2f fused=%.2f unfused=%.2f us\n",repacked,width,times[0][3],times[1][3],times[2][3]);
        }
    }
    gpu.free(gate); gpu.free(out); gpu.free(norm); gpu.free(lo); gpu.free(packed); gpu.free(weights);
} catch(const std::exception &e) { std::fprintf(stderr,"FAIL %s\n",e.what()); return 1; }

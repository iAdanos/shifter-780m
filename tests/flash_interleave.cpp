// Build with -std=c++20 -Isrc and link build/vk.o -lvulkan.
// Pass the Flash Next shader directory. Compare every output bit, including
// the padding around active rows, across dense and sparse attention.
#include "vk.hpp"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <stdexcept>

struct Args { uint64_t position, b, c, d, e, f, g, h, i, j, k, l; };

int main(int argc, char **argv) {
  if (argc != 2) return 2;
  const std::filesystem::path dir(argv[1]);
  vk::Gpu gpu(true);
  auto alloc = [&](size_t n) { return gpu.alloc_host(n*4, "attention"); };
  constexpr unsigned maxBatch = 128, words = 65536 * maxBatch;
  auto pos = alloc(65*maxBatch), kv = alloc(512*33024), q = alloc(24*256*maxBatch);
  auto keep = alloc(512*maxBatch), gate = alloc(24*512*maxBatch), scores = alloc(words);
  auto out = alloc(words), ref = alloc(words);
  std::mt19937 rng(1735);
  for (size_t i = 0; i < kv.size/4; ++i)
    static_cast<uint32_t *>(kv.map)[i] = (rng() & 0x83ff83ffu) | 0x30003000u;
  for (auto *b : {&q, &gate})
    for (size_t i = 0; i < b->size/4; ++i)
      static_cast<float *>(b->map)[i] = float(int(rng()%251)-125) / 256.f;
  auto dual=gpu.pipeline(dir/"attention-dual.spv",sizeof(Args),{0u,3u,1u});
  unsigned cases = 0,dualCases=0;
  for (unsigned n : {3u,4u,5u,6u,7u,8u,16u,32u,48u,64u,128u}) {
    bool split = n <= 8;
    unsigned config = split ? (n > 4 ? 12 : 6) : 3;
    auto path = dir / (split ? "split.spv" : "attention.spv");
    for (unsigned base : {0u,27u,2043u,2048u,8192u,32767u}) {
      for (unsigned i = 0; i < n; ++i) {
        static_cast<float *>(pos.map)[65*i] = float(base+i);
        unsigned step = std::max(1u, (base+i+1) / 2048);
        for (unsigned j = 0; j < 512; ++j)
          static_cast<uint32_t *>(keep.map)[512*i + j] = j*step + rng()%step;
      }
      for (unsigned op = 0; op < (split ? 1u : 2u); ++op) {
        unsigned grid = split ? 192/config : (op ? 2 : 258);
        unsigned strip = split ? n : (n%32 ? 16 : 32);
        auto run = [&](vk::Buffer &dest, unsigned order) {
          auto pipe = gpu.pipeline(path, sizeof(Args), {op, config, order});
          Args p = op ? Args{pos.address,scores.address,kv.address,gate.address,dest.address,keep.address}
                      : Args{pos.address,kv.address,q.address,dest.address,keep.address};
          std::memset(dest.map, 0x55, words*4);
          gpu.begin();
          gpu.dispatch(pipe,p,order ? strip : grid,order ? grid : n,order ? n/strip : 1);
          gpu.host_barrier();
          gpu.submit_wait();
        };
        run(ref,0);
        run(out,1);
        if (std::memcmp(ref.map,out.map,words*4) != 0)
          throw std::runtime_error("interleaved query mismatch");
        if (!split && op == 0) {
          std::memcpy(scores.map,ref.map,words*4);
          Args p{pos.address,kv.address,q.address,out.address,keep.address};
          unsigned visible=std::min(base+n,2051u);
          std::memset(out.map,0x55,words*4);
          gpu.begin();
          gpu.dispatch(dual,p,strip,2*((visible+31)/32),n/strip);
          gpu.host_barrier();
          gpu.submit_wait();
          if (std::memcmp(ref.map,out.map,words*4) != 0)
            throw std::runtime_error("dual query mismatch");
          ++dualCases;
        }
        ++cases;
      }
    }
  }
  std::printf("PASS bitwise attention cases=%u dual=%u\n",cases,dualCases);
}

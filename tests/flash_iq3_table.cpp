// Compare the IQ3_XXS byte and half tables at each routed width.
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

struct Job { uint64_t w, x, y; };
struct Push { uint64_t jobs, grid; uint32_t cols, rows; };

int main(int argc, char **argv) {
  if (argc != 2) return 2;
  vk::Gpu gpu;
  std::mt19937 rng(35819);
  constexpr unsigned K = 2560, rows = 637, step = 640, guard = 32, words = 8*step+2*guard;
  auto w = gpu.alloc_host(rows*10*98, "weights");
  auto table = gpu.alloc_host(4096, "IQ3 tables");
  auto x = gpu.alloc_host(8*K*4, "activations");
  auto y = gpu.alloc_host(words*4, "output");
  auto jobs = gpu.alloc_host(8*sizeof(Job), "descriptors");
  for (unsigned i=0; i<256; ++i) {
    uint32_t entry = ggml_tables::iq3xxs_grid[i];
    static_cast<uint64_t *>(table.map)[i] = entry;
    for (unsigned j=0; j<4; ++j) {
      auto h = _Float16(uint8_t(entry >> (8*j)));
      static_cast<uint16_t *>(table.map)[1024+4*i+j] = std::bit_cast<uint16_t>(h);
    }
  }
  for (unsigned i=0; i<rows*10; ++i) {
    auto b = static_cast<uint8_t *>(w.map) + i*98;
    uint16_t scale = 0x0800 + rng()%0x1800;
    std::memcpy(b, &scale, 2);
    for (unsigned j=2; j<98; ++j) b[j] = rng();
  }
  for (unsigned i=0; i<8*K; ++i)
    static_cast<float *>(x.map)[i] = (int(rng()%20001)-10000)*0.00005f;
  for (unsigned i=0; i<8; ++i)
    static_cast<Job *>(jobs.map)[i] = {w.address, x.address+4*K*i, y.address+4*(guard+i*step)};
  Push p{jobs.address, table.address, K, rows};
  auto out = static_cast<uint32_t *>(y.map);
  std::vector<uint32_t> ref(words);
  for (unsigned count : {1u,2u,3u,4u,8u}) {
    auto path = std::filesystem::path(argv[1]) / (count==1 ? "iq-single.spv" : "iq.spv");
    for (unsigned mode : {0u,1u}) {
      auto pipe = gpu.pipeline(path, sizeof(Push), {18,count,mode});
      std::fill_n(out, words, 0xffffffffu);
      gpu.begin();
      gpu.dispatch(pipe,p,(rows+3)/4,1);
      gpu.host_barrier();
      gpu.submit_wait();
      for (unsigned i=0; i<words; ++i) {
        const unsigned r = i-guard;
        if (r < count*step && r%step < rows) {
          if (!std::isfinite(std::bit_cast<float>(out[i]))) return 1;
        } else if (out[i]!=0xffffffffu) return 1;
        if (!mode) ref[i]=out[i];
        else if (ref[i]!=out[i]) {
          fprintf(stderr,"IQ3 width %u word %u mismatch\n",count,i);
          return 1;
        }
      }
    }
  }
  puts("PASS IQ3_XXS table widths 1/2/3/4/8 including tail rows and guards");
}

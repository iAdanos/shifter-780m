#pragma once
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <numeric>
#if defined(__AVX512F__)
#include <immintrin.h>
#endif

// Return the strictly ordered target IDs or defer to NumPy for ties/NaN.
// Keep one runner-up to include ties crossing the top-k boundary. Most
// 16-float lines are below the running cutoff and need no index writes.
namespace flash_topk {
inline bool order(const float *row, int n, int k, int32_t *out) {
    if (!row || !out || k<1 || k>128 || k>=n) return false;
    int32_t best[129];
    std::iota(best,best+k+1,0);
    for(int i=0;i<=k;i++) if(std::isnan(row[i])) return false;
    std::sort(best,best+k+1,[row](int a,int b){return row[a]>row[b];});
    auto visit=[&](int i) {
        float v=row[i];
        if(std::isnan(v)) return false;
        if(v>row[best[k]]) {
            int j=k;
            while(j && v>row[best[j-1]]) {
                best[j]=best[j-1];
                --j;
            }
            best[j]=i;
        }
        return true;
    };
    int i=k+1;
#if defined(__AVX512F__)
    for(;i<=n-16;i+=16) {
        __m512 v=_mm512_loadu_ps(row+i);
        unsigned mask=_mm512_cmp_ps_mask(v,_mm512_set1_ps(row[best[k]]),_CMP_NLE_UQ);
        for(;mask;mask&=mask-1) if(!visit(i+std::countr_zero(mask))) return false;
    }
#endif
    for(;i<n;i++) if(!visit(i)) return false;
    for(int j=0;j<k;j++) if(row[best[j]]==row[best[j+1]]) return false;
    std::copy_n(best,k,out);
    return true;
}
}

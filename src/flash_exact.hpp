#pragma once

#include <cstdint>

// flash_exact.comp emits two commands per width and up to 80 jobs per
// projection. The first command addresses interleaved gate/up groups.
namespace flash_exact {
constexpr uint32_t maxWidth=8, jobs=80, jobBytes=24;
// Keep the ordinary group indices unchanged. Derive the reverse mapping
// from this same array when recording the exact-width dispatches.
constexpr uint32_t widths[maxWidth]={8,4,2,1,3,5,6,7};
constexpr uint32_t slot(uint32_t width) {
    for (uint32_t g=0;g<maxWidth;g++) if (widths[g]==width) return g;
    return maxWidth;
}
constexpr uint32_t header=maxWidth*2*12;
constexpr uint32_t bytes=header+maxWidth*3*jobs*jobBytes;
constexpr uint32_t command(uint32_t width,bool down) {
    return ((width-1)*2+down)*12;
}
constexpr uint32_t list(uint32_t width,bool down) {
    return header+((width-1)*3+(down?2:0))*jobs*jobBytes;
}
} // namespace flash_exact

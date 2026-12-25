const int iq4[16] = int[16](-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113);
#ifdef FLASH_SINGLE_JOB
float iq4source;
#else
shared float table[16];
#endif
const uint stride = format == 42u ? 180u : format == 6u ? 440u : 360u;

// Each lane owns four consecutive columns in each of five 128-column
// strips. GGUF blocks guarantee 16-bit but not 32-bit alignment.
vec4 unpack4(uint64_t row, uint lane, uint strip) {
    if (format == 42u) { // Q2_0: one byte contains four adjacent codes.
        uint64_t block = row + strip*36u + (lane >> 4)*18u;
        uint bits = uint(U8(block).v[2u+(lane & 15u)]);
        vec4 v = vec4((uvec4(bits) >> uvec4(0,2,4,6)) & 3u) - 1.0;
        return v * float(F16(block).v[0]);
    }
    // IQ4_NL and Q5_0 both store the high nibbles 16 columns
    // after their low-nibble partners.
    uint64_t block = row + (strip*4u+(lane >> 3))*(format == 6u ? 22u : 18u);
    uint offset = (format == 6u ? 3u : 1u) + (lane & 3u)*2u;
    uint bytes = uint(U16(block).v[offset]) | (uint(U16(block).v[offset+1]) << 16);
    uvec4 code = (uvec4(bytes >> (lane & 4u)) >> uvec4(0,8,16,24)) & 15u;
    float d = float(F16(block).v[0]);
    if (format == 6u) {
        uint high = uint(U8(block).v[2u+((lane & 7u) >> 1)]) >> ((lane & 1u)*4u);
        code |= ((uvec4(high) >> uvec4(0,1,2,3)) & 1u) << 4;
        return (vec4(code)-16.0)*d;
    }
#ifdef FLASH_SINGLE_JOB
    return vec4(subgroupShuffle(iq4source,code.x),subgroupShuffle(iq4source,code.y),
                subgroupShuffle(iq4source,code.z),subgroupShuffle(iq4source,code.w))*d;
#else
    return vec4(table[code.x],table[code.y],table[code.z],table[code.w])*d;
#endif
}

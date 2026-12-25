uint packed4(uint64_t a) {
    return uint(U16(a).v[0]) | (uint(U16(a).v[1]) << 16);
}

vec4 verifyWeight(uint64_t row, uint j) {
    if (format==8u) {
        uint64_t block=row+(j/8u)*34u;
        uint bits=packed4(block+2u+(j%8u)*4u);
        return vec4(ivec4(uvec4(bits)<<uvec4(24,16,8,0))>>24)*float(F16(block).v[0]);
    }
    uint64_t block=row+(j/64u)*210u;
    uint part=(j/32u)%2u, group=(j/8u)%4u, lane=(j%8u)*4u;
    uint lo=packed4(block+64u*part+32u*(group%2u)+lane);
    uint hi=packed4(block+128u+32u*part+lane);
    uint bits=((lo>>(4u*(group/2u)))&0x0f0f0f0fu) |
              (((hi>>(2u*group))&0x03030303u)<<4u);
    float scale=float(F16(block+208u).v[0])*float(I8(block).v[192u+(j%64u)/4u]);
    return (vec4((uvec4(bits)>>uvec4(0,8,16,24))&63u)-32.0)*scale;
}

#ifdef ROUTED_JOBS
struct Job { uint64_t weights, inputData, outputData; };
layout(buffer_reference, scalar, buffer_reference_align = 8) readonly buffer Jobs { Job item[]; };
layout(push_constant, scalar) uniform Params {
    uint64_t jobs, grid;
    uint columns, rows;
} p;
#define WEIGHTS Jobs(p.jobs).item[gl_WorkGroupID.y*width].weights
#define INPUT_DATA Jobs(p.jobs).item[gl_WorkGroupID.y*width].inputData
#define OUTPUT_DATA Jobs(p.jobs).item[gl_WorkGroupID.y*width].outputData
#define X4_AT(t) F4(Jobs(p.jobs).item[gl_WorkGroupID.y*width+(t)].inputData)
#define Y_AT(t) F32(Jobs(p.jobs).item[gl_WorkGroupID.y*width+(t)].outputData)
#define TOKEN 0u
#else
layout(push_constant, scalar) uniform Params {
    uint64_t weights, inputData, outputData;
    uint columns, rows;
#ifdef IQ_GRID
    uint64_t grid;
#endif
} p;
#define WEIGHTS p.weights
#define INPUT_DATA p.inputData
#define OUTPUT_DATA p.outputData
#define X4_AT(t) F4(INPUT_DATA + uint64_t(gl_WorkGroupID.y*width+(t))*p.columns*4u)
#define Y_AT(t) F32(OUTPUT_DATA + uint64_t(gl_WorkGroupID.y*width+(t))*p.rows*4u)
#define TOKEN gl_WorkGroupID.y
#endif

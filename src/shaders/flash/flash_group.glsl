// Three VkDispatchIndirectCommands, then the projection parameters.
// At most 512 + 40960/16 tile descriptors precede the assignment vector.
layout(buffer_reference,scalar,buffer_reference_align=8) buffer Routes {
    uint64_t weights[3], bytes[3], inputs[3], outputs[3];
    uvec2 tiles[];
};
const uint HEADER = 64u;
const uint ASSIGNMENTS = 32768u;

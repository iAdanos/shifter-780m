// The host only updates the control words before submitting the graph.
// [0] live rows, [1] pilot tile count, [2..batch] proposed token IDs.
// [9] used rows, [10..17] winners, [18..2065] reduction scratch.
layout(push_constant,scalar) uniform HeadPush {
    uint64_t table,inputData,outputData,control,indirect;
    uint columns,vocab,rows,batch;
} head;

// Isolated llama.cpp oracle for the Flash-Next port; never linked into Shifter.
#include <llama.h>
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
int main(int argc, char **argv) {
    if (argc != 3) return 2;
    ggml_backend_load_all();
    llama_backend_init();
    auto mp = llama_model_default_params();
    llama_model_tensor_buft_override overrides[] = {
        {"per_layer_token_embd.weight",ggml_backend_cpu_buffer_type()},
        {"^blk\\.([0-9]|[12][0-9]|3[01])\\.",ggml_backend_cpu_buffer_type()},{nullptr,nullptr}};
    mp.tensor_buft_overrides = overrides;
    mp.n_gpu_layers = 16;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.no_host = true;
    mp.use_extra_bufts = false;
    auto model = llama_model_load_from_file(argv[1],mp);
    if (!model) return 3;
    auto cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_batch = 128;
    cp.n_ubatch = 128;
    auto ctx = llama_init_from_model(model,cp);
    if (!ctx) return 4;
    auto vocab = llama_model_get_vocab(model);
    int nv = llama_vocab_n_tokens(vocab);
    std::string prompt = argv[2];
    std::vector<llama_token> ids(128);
    int n = llama_tokenize(vocab,prompt.data(),prompt.size(),ids.data(),ids.size(),false,false);
    if (n <= 1) return 5;
    ids.resize(n);
    for (auto id : ids) std::cout << id << " ";
    std::cout << "\n";
    std::ofstream out("oracle.bin",std::ios::binary);
    for (int rep = 0; rep < 4; ++rep) {
        llama_memory_clear(llama_get_memory(ctx),true);
        auto b = llama_batch_init(n,0,1);
        b.n_tokens = n;
        for (int i=0; i<n; ++i) {
            b.token[i]=ids[i]; b.pos[i]=i; b.n_seq_id[i]=1; b.seq_id[i][0]=0;
            b.logits[i]=rep==0 || i==n-1;
        }
        auto start=Clock::now();
        if (llama_decode(ctx,b)) return 6;
        llama_synchronize(ctx);
        double pp = std::chrono::duration<double>(Clock::now()-start).count();
        if (!rep) for (int i=0;i<n;++i)
            out.write(reinterpret_cast<char *>(llama_get_logits_ith(ctx,i)),nv*sizeof(float));
        auto last = llama_get_logits_ith(ctx,-1);
        auto tok = llama_token(std::max_element(last,last+nv)-last);
        std::cout << "pp " << pp << " next " << tok;
        start = Clock::now();
        for (int i=0;i<3;++i) {
            auto batch = llama_batch_get_one(&tok,1);
            if (llama_decode(ctx,batch)) return 7;
            last=llama_get_logits_ith(ctx,-1);
            tok=std::max_element(last,last+nv)-last;
            std::cout << " " << tok;
        }
        std::cout << " decode " << std::chrono::duration<double>(Clock::now()-start).count() << std::endl;
        llama_batch_free(b);
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}

// Fixed-token throughput oracle. See docs/flash-next.md.
#include <llama.h>
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
int main(int argc, char **argv) {
    if (argc != 3 && argc != 4) return 2;
    int limit = argc==4 ? std::stoi(argv[3]) : 128;
    if(limit<2 || limit>16384) return 2;
    ggml_backend_load_all();
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers=999;
    mp.load_mode=argc==4 ? LLAMA_LOAD_MODE_MMAP : LLAMA_LOAD_MODE_NONE;
    auto model = llama_model_load_from_file(argv[1],mp);
    if (!model) return 3;
    auto cp = llama_context_default_params();
    cp.n_ctx = std::max(4096, limit+256); cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED; cp.n_threads=8; cp.n_threads_batch=16;
    cp.n_batch = limit;
    cp.n_ubatch = std::min(limit,2048);
    auto ctx = llama_init_from_model(model,cp);
    if (!ctx) return 4;
    auto vocab = llama_model_get_vocab(model);
    int nv = llama_vocab_n_tokens(vocab);
    std::string prompt = argv[2];
    std::vector<llama_token> ids(128);
    int n = llama_tokenize(vocab,prompt.data(),prompt.size(),ids.data(),ids.size(),false,false);
    if (argc==4 && n<0) {
        ids.resize(-n);
        n=llama_tokenize(vocab,prompt.data(),prompt.size(),ids.data(),ids.size(),false,false);
    }
    if (n <= 1 || (argc==3 && n>limit)) return 5;
    n=std::min(n,limit);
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
            b.logits[i]=(argc==3 && rep==0) || i==n-1;
        }
        auto start=Clock::now();
        if (llama_decode(ctx,b)) return 6;
        llama_synchronize(ctx);
        double pp = std::chrono::duration<double>(Clock::now()-start).count();
        if (!rep) for (int i=argc==3?0:n-1;i<n;++i)
            out.write(reinterpret_cast<char *>(llama_get_logits_ith(ctx,i)),nv*sizeof(float));
        llama_synchronize(ctx);
        auto tok = ids.back();
        std::cout << "pp " << pp << " forced " << tok;
        start = Clock::now();
        for (int i=0;i<16;++i) {
            auto batch = llama_batch_get_one(&tok,1);
            if (llama_decode(ctx,batch)) return 7;
            llama_synchronize(ctx);
            tok=ids[i%ids.size()];
            std::cout << " " << tok;
        }
        std::cout << " decode " << std::chrono::duration<double>(Clock::now()-start).count() << std::endl;
        llama_batch_free(b);
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}

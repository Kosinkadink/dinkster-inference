// Export same-file CPU reference tokens and first logits through llama.cpp.
#include "llama.h"
#include <fstream>
#include <iterator>
#include <vector>

int main(int argc, char ** argv) {
    if (argc != 5) return 2;
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    auto * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 3;
    const auto * vocab = llama_model_get_vocab(model);
    std::ifstream prompt_file(argv[2]);
    if (!prompt_file) return 4;
    std::string prompt((std::istreambuf_iterator<char>(prompt_file)), {});
    std::vector<llama_token> ids(prompt.size() + 16);
    int count = llama_tokenize(vocab, prompt.data(), prompt.size(), ids.data(), ids.size(), false, true);
    if (count <= 0 || count > 512) return 4;
    ids.resize(count);
    auto cp = llama_context_default_params();
    cp.n_ctx = 1024;
    cp.n_batch = 512;
    cp.n_threads = cp.n_threads_batch = 4;
    cp.type_k = cp.type_v = GGML_TYPE_F32;
    auto * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 5;
    if (llama_decode(ctx, llama_batch_get_one(ids.data(), ids.size()))) return 6;
    const int n_vocab = llama_vocab_n_tokens(vocab);
    std::ofstream logits_file(argv[3], std::ios::binary);
    logits_file.write(reinterpret_cast<char *>(llama_get_logits_ith(ctx, -1)), n_vocab * sizeof(float));
    if (!logits_file) return 8;
    std::vector<llama_token> generated;
    for (int step = 0; step < 3; ++step) {
        const float * logits = llama_get_logits_ith(ctx, -1);
        llama_token token = 0;
        for (int i = 1; i < n_vocab; ++i) if (logits[i] > logits[token]) token = i;
        generated.push_back(token);
        if (step < 2 && llama_decode(ctx, llama_batch_get_one(&token, 1))) return 7;
    }
    std::ofstream out(argv[4]);
    out << "{\"prompt_ids\":[";
    for (size_t i = 0; i < ids.size(); ++i) out << (i ? "," : "") << ids[i];
    out << "],\"generated_ids\":[";
    for (size_t i = 0; i < generated.size(); ++i) out << (i ? "," : "") << generated[i];
    out << "]}\n";
    const bool written = bool(out);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return written ? 0 : 8;
}

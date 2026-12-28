// Adapted from the supplied #2374 compare.cpp; only placement and CPU threads
// are configurable. The generation loop and sampler remain the matched control.
#include "llama.h"
#include <chrono>
#include <cstdlib>

static llama_context *ctx;
static llama_sampler *chain;
static llama_sampler_seq_config cfg;
static double prefill_ms;

extern "C" void load(const char *file, int layers, int threads) {
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = layers;
    auto model = llama_model_load_from_file(file, mp);
    if (!model) abort();
    auto cp = llama_context_default_params();
    cp.n_ctx = 1024;
    cp.n_batch = cp.n_ubatch = 512;
    cp.n_threads = cp.n_threads_batch = threads;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(chain, llama_sampler_init_greedy());
    cfg = {0, chain};
    cp.samplers = &cfg;
    cp.n_samplers = 1;
    ctx = llama_init_from_model(model, cp);
    if (!ctx) abort();
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
}

extern "C" void run(int *ids, int *out, int n) {
    const auto start = std::chrono::steady_clock::now();
    llama_memory_clear(llama_get_memory(ctx), false);
    llama_sampler_reset(chain);
    for (int i = 0; i < n; ++i) {
        if (llama_decode(ctx, llama_batch_get_one(i ? out + i - 1 : ids, i ? 1 : 512))) abort();
        out[i] = llama_sampler_sample(chain, ctx, -1);
        if (i == 0) prefill_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
    }
    llama_synchronize(ctx);
}

extern "C" double last_prefill_ms() { return prefill_ms; }

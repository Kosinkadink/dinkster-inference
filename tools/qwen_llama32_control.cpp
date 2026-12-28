// Isolated retained llama.cpp control with explicit resident placement and BF16 KV.
#include "llama.h"
#include "ggml-backend.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

extern const std::vector<std::pair<std::string, ggml_tensor *>> &
llama_internal_get_tensor_map(const llama_model * model);

static llama_model * model;
static llama_context * ctx;
static llama_sampler * chain;
static llama_sampler_seq_config cfg;
static double prefill_ms;

extern "C" void load(const char * file, int split, int threads) {
    llama_backend_init();
    auto mp = llama_model_default_params();
    ggml_backend_dev_t devices[] = {
        ggml_backend_dev_by_name("CUDA0"),
        split ? ggml_backend_dev_by_name("CUDA1") : nullptr,
        nullptr,
    };
    if (!devices[0] || (split && !devices[1])) abort();
    auto embedding_buft = ggml_backend_dev_buffer_type(devices[0]);
    llama_model_tensor_buft_override overrides[] = {
        {"^token_embd\\.weight$", embedding_buft}, {nullptr, nullptr},
    };
    std::vector<float> proportions(llama_max_devices(), 0.0f);
    proportions[0] = split ? 32.0f : 1.0f;
    if (split) proportions[1] = 33.0f;
    mp.devices = devices;
    mp.n_gpu_layers = -1;
    mp.split_mode = split ? LLAMA_SPLIT_MODE_LAYER : LLAMA_SPLIT_MODE_NONE;
    mp.tensor_split = proportions.data();
    mp.tensor_buft_overrides = overrides;
    model = llama_model_load_from_file(file, mp);
    if (!model) abort();
    for (const auto & item : llama_internal_get_tensor_map(model)) {
        auto * tensor = item.second;
        std::fprintf(stderr, "TENSOR %s %s %s %zu\n", item.first.c_str(),
            ggml_type_name(tensor->type),
            ggml_backend_buft_name(ggml_backend_buffer_get_type(tensor->buffer)),
            ggml_nbytes(tensor));
    }
    auto cp = llama_context_default_params();
    cp.n_ctx = 1024;
    cp.n_batch = cp.n_ubatch = 512;
    cp.n_threads = cp.n_threads_batch = threads;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = cp.type_v = GGML_TYPE_BF16;
    chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(chain, llama_sampler_init_greedy());
    cfg = {0, chain};
    cp.samplers = &cfg;
    cp.n_samplers = 1;
    ctx = llama_init_from_model(model, cp);
    if (!ctx) abort();
}

extern "C" void run(int * ids, int * out, int n) {
    const auto start = std::chrono::steady_clock::now();
    llama_memory_clear(llama_get_memory(ctx), false);
    llama_sampler_reset(chain);
    for (int i = 0; i < n; ++i) {
        if (llama_decode(ctx, llama_batch_get_one(i ? out + i - 1 : ids, i ? 1 : 512))) abort();
        out[i] = llama_sampler_sample(chain, ctx, -1);
        if (i == 0) {
            llama_synchronize(ctx);
            prefill_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start).count();
        }
    }
    llama_synchronize(ctx);
}

extern "C" double last_prefill_ms() { return prefill_ms; }

extern "C" void close_model() {
    llama_free(ctx);
    llama_sampler_free(chain);
    llama_model_free(model);
    llama_backend_free();
}

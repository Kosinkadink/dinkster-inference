#include "llama.h"
#include "ggml-backend.h"
#include <cstdlib>
#include <fstream>
#include <set>
#include <string>
#include <vector>

struct trace_state {
    std::string prefix;
    std::set<std::string> seen;
};

static void dump_tensor(ggml_tensor * tensor, const std::string & name, trace_state & state) {
    std::vector<char> bytes(ggml_nbytes(tensor));
    ggml_backend_tensor_get(tensor, bytes.data(), 0, bytes.size());
    std::ofstream data(state.prefix + "-" + name + ".bin", std::ios::binary);
    data.write(bytes.data(), bytes.size());
    std::ofstream meta(state.prefix + "-" + name + ".json");
    meta << "{\"type\":" << tensor->type << ",\"ne\":[";
    for (int i = 0; i < 4; ++i) meta << (i ? "," : "") << tensor->ne[i];
    meta << "],\"nb\":[";
    for (int i = 0; i < 4; ++i) meta << (i ? "," : "") << tensor->nb[i];
    meta << "],\"bytes\":" << bytes.size() << "}\n";
}

static bool trace_callback(ggml_tensor * tensor, bool ask, void * opaque) {
    auto & state = *static_cast<trace_state *>(opaque);
    std::string name = ggml_get_name(tensor);
    const bool selected = (name == "embd" || name == "inp_embd" || name.ends_with("-0")) && !state.seen.count(name);
    if (ask) return selected;
    if (!selected) return true;
    state.seen.insert(name);
    dump_tensor(tensor, name, state);
    if (name == "Qcur-0" && tensor->op == GGML_OP_MUL_MAT) {
        dump_tensor(tensor->src[1], "qinput", state);
    }
    return true;
}

static llama_context * traced_init(llama_model * model, llama_context_params params) {
    static trace_state state{std::getenv("GGUF_TRACE_PREFIX"), {}};
    params.cb_eval = trace_callback;
    params.cb_eval_user_data = &state;
    return llama_init_from_model(model, params);
}

#define llama_init_from_model traced_init
#include "gguf_reference_cpu.cpp"

// Browser build. Same network and checkpoint as the CLI, returned as JSON so the
// page can draw the real hidden states.
#include <emscripten/emscripten.h>
#include "checkpoint.h"
#include "inference.h"

static Embeddings e1;
static BIGRU fwd(32, 16), bwd(32, 16);
static Denselayer D(6, 64);
static Softmax S;
static IX I(32, 16);
static vector<double> weights;
static string reply;

static string json_text(const string& text)
{
    // Tokens are [a-z0-9_] and messages are ours, so quotes and slashes suffice.
    string out = "\"";
    for (char c : text) { if (c == '"' || c == '\\') out += '\\'; out += c; }
    return out + "\"";
}

template <class Range> static string numbers(const Range& values)
{
    ostringstream out;
    out << setprecision(17) << '[';
    for (Eigen::Index i = 0; i < Eigen::Index(values.size()); ++i) out << (i ? "," : "") << values[i];
    out << ']';
    return out.str();
}

static string states(const vector<GRUCache>& steps, bool reversed)
{
    string out = "[";
    for (size_t i = 0; i < steps.size(); ++i)
        out += (i ? "," : "") + numbers(steps[reversed ? steps.size()-1-i : i].ht);
    return out + "]";
}

static const char* fail(const exception& e)
{
    reply = "{\"error\":" + json_text(e.what()) + "}";
    return reply.c_str();
}

extern "C" {

EMSCRIPTEN_KEEPALIVE const char* tb_load(const char* path)
try {
    load_model model(path);
    model.load_Model();
    model.load_parameters(path, e1, fwd, bwd, D);
    weights.clear();
    string tensors;
    for (string name : {"fwd.Wr","fwd.Ur","fwd.br","fwd.Wz","fwd.Uz","fwd.bz","fwd.Wh","fwd.Uh","fwd.bh",
                        "bwd.Wr","bwd.Ur","bwd.br","bwd.Wz","bwd.Uz","bwd.bz","bwd.Wh","bwd.Uh","bwd.bh",
                        "dense.W","dense.b"}) {
        const auto& t = model.tensors.at(name);
        tensors += string(tensors.empty() ? "" : ",") + "{\"name\":" + json_text(name) +
                   ",\"rows\":" + to_string(t.rows()) + ",\"cols\":" + to_string(t.cols()) + "}";
        weights.insert(weights.end(), t.data(), t.data()+t.size());
    }
    vector<string> labels(e1.labelVocab.size());
    for (const auto& it : e1.labelVocab) labels[it.second] = it.first;
    string names;
    for (const auto& label : labels) names += (names.empty() ? "" : ",") + json_text(label);
    ostringstream out;
    out << "{\"epoch\":" << model.epoch << ",\"loss\":" << model.train_loss
        << ",\"accuracy\":" << model.train_accuracy << ",\"vocabulary\":" << model.vocabulary.size()
        << ",\"labels\":[" << names << "],\"tensors\":[" << tensors << "]}";
    reply = out.str();
    return reply.c_str();
} catch (const exception& e) { return fail(e); }

EMSCRIPTEN_KEEPALIVE double* tb_weights() { return weights.data(); }
EMSCRIPTEN_KEEPALIVE int tb_weight_count() { return int(weights.size()); }

EMSCRIPTEN_KEEPALIVE const char* tb_classify(const char* text)
try {
    auto tokens = I.itokenizer(text);
    if (tokens.empty()) throw runtime_error("Empty input");
    auto ids = I.ivocab(e1.vocabulary, tokens);
    auto embeddings = I.iembeddings(e1.embeddingTable, ids);
    auto hidden = I.iGRU(embeddings, fwd, bwd);
    auto probabilities = I.ids(hidden, D, S);
    string words, known;
    for (size_t i = 0; i < tokens.size(); ++i) {
        words += (i ? "," : "") + json_text(tokens[i]);
        known += string(i ? "," : "") + (ids[i] == 1 ? "false" : "true");
    }
    reply = "{\"tokens\":[" + words + "],\"known\":[" + known + "],\"forward\":" + states(fwd.cache[0], false) +
            ",\"backward\":" + states(bwd.cache[0], true) + ",\"probabilities\":" + numbers(probabilities[0]) + "}";
    return reply.c_str();
} catch (const exception& e) { return fail(e); }

}

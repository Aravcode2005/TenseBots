// data.cpp — math helpers, CSV loading, tokenizer, vocab, train/test split.
#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <stdexcept>

#include "nn.h"

namespace tb {

// ---------- math helpers ----------
void Mat::zero() { std::fill(d.begin(), d.end(), 0.f); }

void Mat::randomize(std::mt19937& rng, float scale) {
    std::uniform_real_distribution<float> u(-scale, scale);
    for (float& v : d) v = u(rng);
}

Vec matvec(const Mat& M, const Vec& x) {
    Vec y(M.rows, 0.f);
    for (int r = 0; r < M.rows; ++r) {
        const float* row = &M.d[static_cast<size_t>(r) * M.cols];
        float s = 0.f;
        for (int c = 0; c < M.cols; ++c) s += row[c] * x[c];
        y[r] = s;
    }
    return y;
}

Vec matTvec(const Mat& M, const Vec& x) {
    Vec y(M.cols, 0.f);
    for (int r = 0; r < M.rows; ++r) {
        const float* row = &M.d[static_cast<size_t>(r) * M.cols];
        for (int c = 0; c < M.cols; ++c) y[c] += row[c] * x[r];
    }
    return y;
}

void addOuter(Mat& G, const Vec& a, const Vec& b) {
    for (int r = 0; r < G.rows; ++r) {
        float* row = &G.d[static_cast<size_t>(r) * G.cols];
        for (int c = 0; c < G.cols; ++c) row[c] += a[r] * b[c];
    }
}

float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }

static float clampf(float g, float clip) { return std::max(-clip, std::min(clip, g)); }

void sgdStep(Mat& W, const Mat& dW, float lr, float clip) {
    for (size_t i = 0; i < W.d.size(); ++i) W.d[i] -= lr * clampf(dW.d[i], clip);
}

void sgdStep(Vec& b, const Vec& db, float lr, float clip) {
    for (size_t i = 0; i < b.size(); ++i) b[i] -= lr * clampf(db[i], clip);
}

// ---------- tokenizer / vocab ----------
std::vector<std::string> tokenize(const std::string& text) {
    std::vector<std::string> out;
    std::string cur;
    for (unsigned char ch : text) {
        if (std::isalnum(ch)) {
            cur += static_cast<char>(std::tolower(ch));
        } else if (!cur.empty()) {
            out.push_back(cur);
            cur.clear();
        }
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}

int Vocab::add(const std::string& w) {
    auto it = idx.find(w);
    if (it != idx.end()) return it->second;
    int id = size();
    idx.emplace(w, id);
    words.push_back(w);
    return id;
}

int Vocab::get(const std::string& w) const {
    auto it = idx.find(w);
    return it == idx.end() ? kUnk : it->second;
}

std::vector<int> Vocab::encode(const std::string& text) const {
    std::vector<int> ids;
    for (const auto& w : tokenize(text)) ids.push_back(get(w));
    if (ids.empty()) ids.push_back(kUnk);  // never feed an empty sequence
    return ids;
}

// ---------- CSV ----------
// Splits one CSV line into fields, honouring "quoted, fields" and "" escapes.
static std::vector<std::string> splitCsvLine(const std::string& line) {
    std::vector<std::string> fields;
    std::string cur;
    bool inQuotes = false;
    for (size_t i = 0; i < line.size(); ++i) {
        char c = line[i];
        if (inQuotes) {
            if (c == '"' && i + 1 < line.size() && line[i + 1] == '"') {
                cur += '"';
                ++i;
            } else if (c == '"') {
                inQuotes = false;
            } else {
                cur += c;
            }
        } else if (c == '"') {
            inQuotes = true;
        } else if (c == ',') {
            fields.push_back(cur);
            cur.clear();
        } else if (c != '\r') {
            cur += c;
        }
    }
    fields.push_back(cur);
    return fields;
}

Dataset loadCsv(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);
    Dataset ds;
    std::unordered_map<std::string, int> labelIdx;
    std::string line;
    std::getline(in, line);  // header
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        auto f = splitCsvLine(line);
        if (f.size() < 2) continue;
        const std::string& label = f.back();
        auto it = labelIdx.find(label);
        int id;
        if (it == labelIdx.end()) {
            id = static_cast<int>(ds.labelNames.size());
            labelIdx.emplace(label, id);
            ds.labelNames.push_back(label);
        } else {
            id = it->second;
        }
        ds.texts.push_back(f[0]);
        ds.labels.push_back(id);
    }
    return ds;
}

void buildSplits(const Dataset& ds, float testFrac, std::mt19937& rng, Vocab& vocab,
                 std::vector<Example>& train, std::vector<Example>& test) {
    std::vector<size_t> order(ds.texts.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::shuffle(order.begin(), order.end(), rng);
    size_t nTest = static_cast<size_t>(order.size() * testFrac);

    for (size_t k = nTest; k < order.size(); ++k)
        for (const auto& w : tokenize(ds.texts[order[k]])) vocab.add(w);

    train.clear();
    test.clear();
    for (size_t k = 0; k < order.size(); ++k) {
        size_t i = order[k];
        Example ex{vocab.encode(ds.texts[i]), ds.labels[i]};
        (k < nTest ? test : train).push_back(std::move(ex));
    }
}

}  // namespace tb

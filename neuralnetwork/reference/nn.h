// nn.h — shared contract for the TenseBots intent classifier.
// Everyone codes against these declarations. Change them only after agreeing.
//
// Model:  tokens -> Embedding -> GRU -> last hidden state -> Linear -> softmax
#pragma once
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace tb {

using Vec = std::vector<float>;

// Row-major dense matrix.
struct Mat {
    int rows = 0, cols = 0;
    std::vector<float> d;
    Mat() = default;
    Mat(int r, int c) : rows(r), cols(c), d(static_cast<size_t>(r) * c, 0.f) {}
    float& operator()(int r, int c) { return d[static_cast<size_t>(r) * cols + c]; }
    float operator()(int r, int c) const { return d[static_cast<size_t>(r) * cols + c]; }
    void zero();
    void randomize(std::mt19937& rng, float scale);  // uniform in [-scale, scale]
};

// y = M x            (M: rows x cols, x: cols)  -> rows
Vec matvec(const Mat& M, const Vec& x);
// y = M^T x          (M: rows x cols, x: rows)  -> cols
Vec matTvec(const Mat& M, const Vec& x);
// G += a b^T         (G: a.size() x b.size())
void addOuter(Mat& G, const Vec& a, const Vec& b);
float sigmoid(float x);

// SGD update with gradient clipping by value. Leaves grads untouched.
void sgdStep(Mat& W, const Mat& dW, float lr, float clip);
void sgdStep(Vec& b, const Vec& db, float lr, float clip);

// ---------------- data.cpp ----------------
struct Example {
    std::vector<int> tokens;
    int label;
};

std::vector<std::string> tokenize(const std::string& text);  // lowercase, split on non-alnum

struct Vocab {
    static constexpr int kUnk = 0;  // id 0 is <unk>
    std::unordered_map<std::string, int> idx;
    std::vector<std::string> words{"<unk>"};
    int add(const std::string& w);
    int get(const std::string& w) const;  // kUnk if missing
    int size() const { return static_cast<int>(words.size()); }
    std::vector<int> encode(const std::string& text) const;
};

struct Dataset {
    std::vector<std::string> texts;
    std::vector<std::string> labelNames;  // index = class id
    std::vector<int> labels;
};

Dataset loadCsv(const std::string& path);  // header "text,label"; handles quoted fields
// Shuffles and splits into train/test; builds the vocab from train only.
void buildSplits(const Dataset& ds, float testFrac, std::mt19937& rng, Vocab& vocab,
                 std::vector<Example>& train, std::vector<Example>& test);

// ---------------- embedding.cpp ----------------
struct Embedding {
    Mat W, dW;  // vocab x dim
    Embedding(int vocab, int dim, std::mt19937& rng);
    std::vector<Vec> forward(const std::vector<int>& tokens) const;
    void backward(const std::vector<int>& tokens, const std::vector<Vec>& dXs);  // accumulates dW
    void zeroGrad();
    void step(float lr, float clip);
};

// ---------------- gru.cpp (Codex) ----------------
// Standard GRU (Cho et al. 2014), h0 = 0:
//   z_t = sigmoid(Wz x_t + Uz h_{t-1} + bz)
//   r_t = sigmoid(Wr x_t + Ur h_{t-1} + br)
//   n_t = tanh   (Wh x_t + Uh (r_t * h_{t-1}) + bh)
//   h_t = (1 - z_t) * n_t + z_t * h_{t-1}
struct GRU {
    int in, hid;
    Mat Wz, Wr, Wh;  // hid x in
    Mat Uz, Ur, Uh;  // hid x hid
    Vec bz, br, bh;  // hid
    Mat dWz, dWr, dWh, dUz, dUr, dUh;
    Vec dbz, dbr, dbh;

    // Per-timestep cache written by forward(), read by backward().
    std::vector<Vec> xs, hs /* hs[0] = h0, hs[t+1] = h_t */, zs, rs, ns;

    GRU(int in, int hid, std::mt19937& rng);
    Vec forward(const std::vector<Vec>& inputs);             // returns final hidden state
    std::vector<Vec> backward(const Vec& dhLast);            // accumulates grads, returns dL/dx_t
    void zeroGrad();
    void step(float lr, float clip);
};

// ---------------- probabilities.cpp ----------------
Vec softmax(const Vec& logits);                       // numerically stable
float crossEntropy(const Vec& probs, int label);      // -log p[label]
Vec softmaxCrossEntropyGrad(const Vec& probs, int label);  // dL/dlogits = p - onehot

// ---------------- classifier.cpp (you) ----------------
struct Linear {
    Mat W, dW;  // out x in
    Vec b, db;  // out
    Linear(int in, int out, std::mt19937& rng);
    Vec forward(const Vec& x) const;
    Vec backward(const Vec& x, const Vec& dy);  // accumulates grads, returns dL/dx
    void zeroGrad();
    void step(float lr, float clip);
};

}  // namespace tb

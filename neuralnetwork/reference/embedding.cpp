// embedding.cpp — token id -> dense vector lookup table.
#include "nn.h"

namespace tb {

Embedding::Embedding(int vocab, int dim, std::mt19937& rng) : W(vocab, dim), dW(vocab, dim) {
    W.randomize(rng, 0.1f);
}

std::vector<Vec> Embedding::forward(const std::vector<int>& tokens) const {
    std::vector<Vec> out;
    out.reserve(tokens.size());
    for (int t : tokens) {
        const float* row = &W.d[static_cast<size_t>(t) * W.cols];
        out.emplace_back(row, row + W.cols);
    }
    return out;
}

void Embedding::backward(const std::vector<int>& tokens, const std::vector<Vec>& dXs) {
    for (size_t i = 0; i < tokens.size(); ++i) {
        float* row = &dW.d[static_cast<size_t>(tokens[i]) * dW.cols];
        for (int c = 0; c < dW.cols; ++c) row[c] += dXs[i][c];
    }
}

void Embedding::zeroGrad() { dW.zero(); }

void Embedding::step(float lr, float clip) { sgdStep(W, dW, lr, clip); }

}  // namespace tb

// probabilities.cpp — softmax and cross-entropy loss.
#include <algorithm>
#include <cmath>

#include "nn.h"

namespace tb {

Vec softmax(const Vec& logits) {
    float mx = *std::max_element(logits.begin(), logits.end());
    Vec p(logits.size());
    float sum = 0.f;
    for (size_t i = 0; i < logits.size(); ++i) {
        p[i] = std::exp(logits[i] - mx);  // subtract max for numerical stability
        sum += p[i];
    }
    for (float& v : p) v /= sum;
    return p;
}

float crossEntropy(const Vec& probs, int label) {
    return -std::log(std::max(probs[label], 1e-12f));
}

Vec softmaxCrossEntropyGrad(const Vec& probs, int label) {
    Vec g = probs;
    g[label] -= 1.f;
    return g;
}

}  // namespace tb

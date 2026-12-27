// classifier.cpp — output layer, training loop, and main.   *** YOUR FILE ***
//
// Build & run:   make && ./tensebots ../data/tensebots_intent_500.csv
//
// Fill in every TODO. Each one is a few lines. Helpers you can use (see nn.h):
//   matvec, matTvec, addOuter, sgdStep, softmax, crossEntropy, softmaxCrossEntropyGrad
#include <algorithm>
#include <cstdio>
#include <string>

#include "nn.h"

namespace tb {

Linear::Linear(int in, int out, std::mt19937& rng) : W(out, in), dW(out, in), b(out, 0.f), db(out, 0.f) {
    W.randomize(rng, 0.1f);
}

Vec Linear::forward(const Vec& x) const {
    // TODO 1: return W x + b
    (void)x;
    return Vec(b.size(), 0.f);
}

Vec Linear::backward(const Vec& x, const Vec& dy) {
    // TODO 2: dW += dy x^T ; db += dy ; return W^T dy
    (void)x;
    (void)dy;
    return Vec(W.cols, 0.f);
}

void Linear::zeroGrad() {
    dW.zero();
    std::fill(db.begin(), db.end(), 0.f);
}

void Linear::step(float lr, float clip) {
    sgdStep(W, dW, lr, clip);
    sgdStep(b, db, lr, clip);
}

}  // namespace tb

using namespace tb;

int main(int argc, char** argv) {
    const std::string path = argc > 1 ? argv[1] : "../data/tensebots_intent_500.csv";
    const int kEmbed = 32, kHidden = 64, kEpochs = 30;
    const float kLr = 0.05f, kClip = 5.f;

    std::mt19937 rng(42);
    Dataset ds = loadCsv(path);
    Vocab vocab;
    std::vector<Example> train, test;
    buildSplits(ds, 0.2f, rng, vocab, train, test);
    std::printf("vocab=%d train=%zu test=%zu classes=%zu\n", vocab.size(), train.size(), test.size(),
                ds.labelNames.size());

    Embedding emb(vocab.size(), kEmbed, rng);
    GRU gru(kEmbed, kHidden, rng);
    Linear out(kHidden, static_cast<int>(ds.labelNames.size()), rng);

    for (int epoch = 1; epoch <= kEpochs; ++epoch) {
        std::shuffle(train.begin(), train.end(), rng);
        float totalLoss = 0.f;
        int correct = 0;

        for (const Example& ex : train) {
            // TODO 3: one training step on `ex` (per-example SGD):
            //   1. zeroGrad() on emb, gru, out
            //   2. forward:  xs = emb.forward(ex.tokens); h = gru.forward(xs);
            //                logits = out.forward(h); p = softmax(logits)
            //   3. totalLoss += crossEntropy(p, ex.label); count correct if argmax(p) == ex.label
            //   4. backward: dlogits = softmaxCrossEntropyGrad(p, ex.label)
            //                dh = out.backward(h, dlogits); dxs = gru.backward(dh);
            //                emb.backward(ex.tokens, dxs)
            //   5. step(kLr, kClip) on emb, gru, out
            (void)ex;
        }

        // TODO 4: compute test accuracy (forward pass only, no backward/step)
        int testCorrect = 0;

        std::printf("epoch %2d  loss %.4f  train acc %.3f  test acc %.3f\n", epoch,
                    totalLoss / train.size(), static_cast<float>(correct) / train.size(),
                    static_cast<float>(testCorrect) / test.size());
    }

    // TODO 5 (stretch): read lines from stdin and print the predicted intent + confidence.
    return 0;
}

#pragma once
// Full-batch training: forward pass, loss, BPTT, clipping, update, checkpoint.
#include "checkpoint.h"
#include "gradients.h"

static int train(const string& dataset, int epochs, const string& output)
{
    constexpr uint32_t seed = 42;
    constexpr double threshold = 1.0;
    srand(seed); // Eigen::Random uses std::rand.
    const auto datasetHash = fingerprint(dataset);
    model_checkpoint checkpoint(output);
    Embeddings e1;
    e1.createClassLabels();
    e1.load_training_rows(dataset);
    auto& bigTablex = e1.bigTable;
    if (bigTablex.empty()) {
        cerr << "No valid examples loaded.\n";
        return 1;
    }
    e1.createEmbeddingTable(16, seed);
    e1.embedding_lookup();
    auto& ori_lookup_nn = e1.embeddinglookup;
    BIGRU fwd(32, 16);
    BIGRU bwd(32, 16);
    Denselayer D(6, 64);
    Softmax S;
    CEL C1;
    BACK_PROP fx(static_cast<int>(bigTablex.size()), D.classes);
    fx.createOHE(bigTablex);

    constexpr double learning_rate = 0.1;
    for (int epoch = 0; epoch <= epochs; ++epoch) {
        auto fwdGRU = fwd.forward_pass(ori_lookup_nn);
        auto bwdGRU = bwd.backward_pass(ori_lookup_nn);
        vector<Eigen::VectorXd> BIGRUCELL(bigTablex.size());
        for (size_t i = 0; i < BIGRUCELL.size(); ++i) {
            BIGRUCELL[i].resize(64);
            BIGRUCELL[i] << fwdGRU[i], bwdGRU[i];
        }
        auto dense_logit = D.dense_layer(BIGRUCELL);
        auto compressed = S.softmax(dense_logit);
        double loss = C1.cross_entropy_loss(bigTablex, compressed);
        if (!std::isfinite(loss)) {
            cerr << "Nonfinite loss at epoch " << epoch << '\n';
            return 1;
        }
        if (epoch % 10 == 0 || epoch == 1 || epoch == epochs) {
            int correct = 0;

            for (size_t i = 0; i < compressed.size(); ++i) {
                Eigen::Index predicted;
                compressed[i].maxCoeff(&predicted);

                if (predicted == bigTablex[i].back())
                    ++correct;
            }

            // Epoch N describes the state after exactly N weight updates.
            if (epoch > 0 && (epoch % 100 == 0 || epoch == epochs)) {
                checkpoint.save_model(
                    e1, fwd, bwd, D, epoch, learning_rate, loss,
                    100.0 * correct / compressed.size(), nullopt, nullopt,
                    threshold, "Batch Gradient Descent", bigTablex.size(), seed,
                    datasetHash, TENSEBOTS_GIT_COMMIT, 0, 1, "RIGHT", "NONE",
                    normalization, tokenizerVersion);
            }
            if (epoch == epochs && getenv("TENSEBOTS_DUMP_PROBS")) {
                for (const auto& probs : compressed)
                    cout << "PROBS " << setprecision(17) << probs.transpose() << '\n';
            }
            cout << setprecision(17) << "Epoch " << epoch << " | Train loss " << loss << " | Train accuracy " << 100.0 * correct / compressed.size() << "%\n";
        }

        if (epoch == epochs)
            break;
        fx.DEEZ(compressed);
        fx.dw(BIGRUCELL);
        fx.db();
        fx.dH(D.W);
        fwd.BPTT(fx.DH, 0);
        bwd.BPTT(fx.DH, 32);
        GRADIENT_CLIPPING G;
        G.clip0(fx.DW, fx.DB);
        G.clip1(
            fwd.dWr, fwd.dUr, fwd.dbr,
            fwd.dWz, fwd.dUz, fwd.dbz,
            fwd.dWh, fwd.dUh, fwd.dbh
        );

        G.clip1(
            bwd.dWr, bwd.dUr, bwd.dbr,
            bwd.dWz, bwd.dUz, bwd.dbz,
            bwd.dWh, bwd.dUh, bwd.dbh
        );

        double gradex = G.clip2();

        if (epoch % 10 == 0){
            cout << "Gradient norm: " << gradex << '\n';
        }
        if (!isfinite(gradex)) throw runtime_error("Nonfinite gradient norm");
        const double scale = gradex <= threshold ? 1.0 : threshold / gradex;
        D.W -= (learning_rate*scale) * fx.DW;
        D.b -= (learning_rate*scale) * fx.DB;
        fwd.updateWeights(learning_rate*scale);
        bwd.updateWeights(learning_rate*scale);
    }

    return 0;
}

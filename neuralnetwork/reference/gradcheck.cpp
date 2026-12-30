// gradcheck.cpp — numerically verifies GRU::backward against finite differences.
// Loss used: L = sum_i w_i * h_T[i] for a fixed random w, so dL/dh_T = w.
// Run:  make gradcheck && ./gradcheck
#include <cmath>
#include <cstdio>
#include <functional>

#include "nn.h"

using namespace tb;

static float lossOf(GRU& g, const std::vector<Vec>& xs, const Vec& w) {
    Vec h = g.forward(xs);
    float L = 0.f;
    for (size_t i = 0; i < h.size(); ++i) L += w[i] * h[i];
    return L;
}

// Compares analytic gradient `grad` of parameter array `param` with central differences.
static bool check(const char* name, float* param, const float* grad, size_t n,
                  const std::function<float()>& loss) {
    const float eps = 1e-3f;
    float worst = 0.f;
    for (size_t i = 0; i < n; ++i) {
        float old = param[i];
        param[i] = old + eps;
        float lp = loss();
        param[i] = old - eps;
        float lm = loss();
        param[i] = old;
        float num = (lp - lm) / (2 * eps);
        float rel = std::fabs(num - grad[i]) / std::fmax(1e-2f, std::fabs(num) + std::fabs(grad[i]));
        worst = std::fmax(worst, rel);
    }
    bool ok = worst < 1e-2f;
    std::printf("  %-4s max rel err %.2e  %s\n", name, worst, ok ? "OK" : "FAIL");
    return ok;
}

int main() {
    std::mt19937 rng(7);
    const int in = 5, hid = 4, T = 6;
    GRU g(in, hid, rng);

    std::uniform_real_distribution<float> u(-1.f, 1.f);
    std::vector<Vec> xs(T, Vec(in));
    for (auto& x : xs)
        for (float& v : x) v = u(rng);
    Vec w(hid);
    for (float& v : w) v = u(rng);

    g.zeroGrad();
    g.forward(xs);
    std::vector<Vec> dxs = g.backward(w);

    // Snapshot analytic grads before the finite-difference loop re-runs forward().
    GRU a = g;
    auto L = [&] { return lossOf(g, xs, w); };

    bool ok = true;
    std::printf("GRU gradient check (in=%d hid=%d T=%d)\n", in, hid, T);
    ok &= check("Wz", g.Wz.d.data(), a.dWz.d.data(), g.Wz.d.size(), L);
    ok &= check("Wr", g.Wr.d.data(), a.dWr.d.data(), g.Wr.d.size(), L);
    ok &= check("Wh", g.Wh.d.data(), a.dWh.d.data(), g.Wh.d.size(), L);
    ok &= check("Uz", g.Uz.d.data(), a.dUz.d.data(), g.Uz.d.size(), L);
    ok &= check("Ur", g.Ur.d.data(), a.dUr.d.data(), g.Ur.d.size(), L);
    ok &= check("Uh", g.Uh.d.data(), a.dUh.d.data(), g.Uh.d.size(), L);
    ok &= check("bz", g.bz.data(), a.dbz.data(), g.bz.size(), L);
    ok &= check("br", g.br.data(), a.dbr.data(), g.br.size(), L);
    ok &= check("bh", g.bh.data(), a.dbh.data(), g.bh.size(), L);

    if (dxs.size() != static_cast<size_t>(T)) {
        std::printf("  dx   FAIL: backward returned %zu grads, expected %d\n", dxs.size(), T);
        ok = false;
    } else {
        for (int t = 0; t < T; ++t) {
            char nm[8];
            std::snprintf(nm, sizeof nm, "x%d", t);
            ok &= check(nm, xs[t].data(), dxs[t].data(), in, L);
        }
    }

    std::printf(ok ? "ALL PASS\n" : "SOME CHECKS FAILED\n");
    return ok ? 0 : 1;
}

#include "nn.h"

#include <algorithm>
#include <cmath>

namespace tb {

GRU::GRU(int in, int hid, std::mt19937& rng)
    : in(in), hid(hid),
      Wz(hid, in), Wr(hid, in), Wh(hid, in),
      Uz(hid, hid), Ur(hid, hid), Uh(hid, hid),
      bz(hid, 0.f), br(hid, 0.f), bh(hid, 0.f),
      dWz(hid, in), dWr(hid, in), dWh(hid, in),
      dUz(hid, hid), dUr(hid, hid), dUh(hid, hid),
      dbz(hid, 0.f), dbr(hid, 0.f), dbh(hid, 0.f) {
    const float scale = 1.f / std::sqrt(static_cast<float>(hid));
    for (Mat* weights : {&Wz, &Wr, &Wh, &Uz, &Ur, &Uh}) {
        weights->randomize(rng, scale);
    }
}

Vec GRU::forward(const std::vector<Vec>& inputs) {
    xs = inputs;
    hs.resize(xs.size() + 1);
    hs[0].assign(hid, 0.f);
    zs.resize(xs.size());
    rs.resize(xs.size());
    ns.resize(xs.size());

    for (size_t t = 0; t < xs.size(); ++t) {
        const Vec& x = xs[t];
        const Vec& prev = hs[t];
        Vec& z = zs[t];
        Vec& r = rs[t];
        z = matvec(Wz, x);
        r = matvec(Wr, x);
        const Vec zRecurrent = matvec(Uz, prev);
        const Vec rRecurrent = matvec(Ur, prev);
        Vec resetHidden(hid);
        for (int i = 0; i < hid; ++i) {
            z[i] = sigmoid(z[i] + zRecurrent[i] + bz[i]);
            r[i] = sigmoid(r[i] + rRecurrent[i] + br[i]);
            resetHidden[i] = r[i] * prev[i];
        }

        Vec& n = ns[t];
        Vec& h = hs[t + 1];
        n = matvec(Wh, x);
        const Vec nRecurrent = matvec(Uh, resetHidden);
        h.resize(hid);
        for (int i = 0; i < hid; ++i) {
            n[i] = std::tanh(n[i] + nRecurrent[i] + bh[i]);
            h[i] = (1.f - z[i]) * n[i] + z[i] * prev[i];
        }
    }
    return hs.back();
}

std::vector<Vec> GRU::backward(const Vec& dhLast) {
    std::vector<Vec> dXs(xs.size());
    Vec dh = dhLast;
    for (size_t remaining = xs.size(); remaining > 0; --remaining) {
        const size_t t = remaining - 1;
        const Vec& x = xs[t];
        const Vec& prev = hs[t];
        const Vec& z = zs[t];
        const Vec& r = rs[t];
        const Vec& n = ns[t];

        // Differentiate the gate and candidate preactivations.
        Vec daZ(hid), daR(hid), daN(hid), resetHidden(hid);
        for (int i = 0; i < hid; ++i) {
            daZ[i] = dh[i] * (prev[i] - n[i]) * z[i] * (1.f - z[i]);
            daN[i] = dh[i] * (1.f - z[i]) * (1.f - n[i] * n[i]);
            resetHidden[i] = r[i] * prev[i];
        }
        const Vec dResetHidden = matTvec(Uh, daN);
        for (int i = 0; i < hid; ++i) {
            daR[i] = dResetHidden[i] * prev[i] * r[i] * (1.f - r[i]);
            dbz[i] += daZ[i];
            dbr[i] += daR[i];
            dbh[i] += daN[i];
        }

        addOuter(dWz, daZ, x);
        addOuter(dWr, daR, x);
        addOuter(dWh, daN, x);
        addOuter(dUz, daZ, prev);
        addOuter(dUr, daR, prev);
        addOuter(dUh, daN, resetHidden);

        Vec& dx = dXs[t];
        dx = matTvec(Wh, daN);
        const Vec dxZ = matTvec(Wz, daZ);
        const Vec dxR = matTvec(Wr, daR);
        for (int i = 0; i < in; ++i) {
            dx[i] += dxZ[i] + dxR[i];
        }

        const Vec dhZ = matTvec(Uz, daZ);
        const Vec dhR = matTvec(Ur, daR);
        for (int i = 0; i < hid; ++i) {
            dh[i] = dh[i] * z[i] + dResetHidden[i] * r[i] + dhZ[i] + dhR[i];
        }
    }
    return dXs;
}

void GRU::zeroGrad() {
    for (Mat* grad : {&dWz, &dWr, &dWh, &dUz, &dUr, &dUh}) {
        grad->zero();
    }
    for (Vec* grad : {&dbz, &dbr, &dbh}) {
        std::fill(grad->begin(), grad->end(), 0.f);
    }
}

void GRU::step(float lr, float clip) {
    sgdStep(Wz, dWz, lr, clip);
    sgdStep(Wr, dWr, lr, clip);
    sgdStep(Wh, dWh, lr, clip);
    sgdStep(Uz, dUz, lr, clip);
    sgdStep(Ur, dUr, lr, clip);
    sgdStep(Uh, dUh, lr, clip);
    sgdStep(bz, dbz, lr, clip);
    sgdStep(br, dbr, lr, clip);
    sgdStep(bh, dbh, lr, clip);
}

}  // namespace tb

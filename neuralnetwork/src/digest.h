#pragma once
// SHA-256 for checkpoints and dataset fingerprints.
// Native builds use OpenSSL. The browser build has no OpenSSL, so it uses the
// small FIPS 180-4 implementation below.
#include "common.h"

using Digest = array<unsigned char,32>;

#ifndef __EMSCRIPTEN__
#include <openssl/evp.h>

class Sha256 {
    unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx{EVP_MD_CTX_new(), EVP_MD_CTX_free};
public:
    Sha256() {
        if (!ctx || EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr) != 1)
            throw runtime_error("SHA-256 initialization failed");
    }
    void update(const void* data, size_t size) {
        if (EVP_DigestUpdate(ctx.get(), data, size) != 1)
            throw runtime_error("SHA-256 update failed");
    }
    Digest finish() {
        Digest digest{};
        if (EVP_DigestFinal_ex(ctx.get(), digest.data(), nullptr) != 1)
            throw runtime_error("SHA-256 finalization failed");
        return digest;
    }
};
#else
class Sha256 {
    array<uint32_t,8> h{0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    array<unsigned char,64> block{};
    size_t used = 0;
    uint64_t total = 0;
    static uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32-n)); }
    void compress() {
        static const uint32_t K[64] = {
            0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
            0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
            0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
            0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
            0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
            0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
            0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
            0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
        uint32_t w[64];
        for (int i=0;i<16;i++)
            w[i] = uint32_t(block[4*i])<<24 | uint32_t(block[4*i+1])<<16 | uint32_t(block[4*i+2])<<8 | block[4*i+3];
        for (int i=16;i<64;i++) {
            uint32_t s0 = rotr(w[i-15],7)^rotr(w[i-15],18)^(w[i-15]>>3);
            uint32_t s1 = rotr(w[i-2],17)^rotr(w[i-2],19)^(w[i-2]>>10);
            w[i] = w[i-16]+s0+w[i-7]+s1;
        }
        auto v = h;
        for (int i=0;i<64;i++) {
            uint32_t s1 = rotr(v[4],6)^rotr(v[4],11)^rotr(v[4],25);
            uint32_t t1 = v[7]+s1+((v[4]&v[5])^(~v[4]&v[6]))+K[i]+w[i];
            uint32_t s0 = rotr(v[0],2)^rotr(v[0],13)^rotr(v[0],22);
            uint32_t t2 = s0+((v[0]&v[1])^(v[0]&v[2])^(v[1]&v[2]));
            v = {t1+t2,v[0],v[1],v[2],v[3]+t1,v[4],v[5],v[6]};
        }
        for (int i=0;i<8;i++) h[i] += v[i];
        used = 0;
    }
public:
    void update(const void* data, size_t size) {
        auto p = static_cast<const unsigned char*>(data);
        total += size;
        while (size--) { block[used++] = *p++; if (used == 64) compress(); }
    }
    Digest finish() {
        const uint64_t bits = total * 8;
        block[used++] = 0x80;
        if (used > 56) { while (used < 64) block[used++] = 0; compress(); }
        while (used < 56) block[used++] = 0;
        for (int i=7;i>=0;i--) block[used++] = static_cast<unsigned char>(bits >> (8*i));
        compress();
        Digest digest{};
        for (int i=0;i<32;i++) digest[i] = static_cast<unsigned char>(h[i/4] >> (24-8*(i%4)));
        return digest;
    }
};
#endif

static Digest calculate_checksum(const string& path) {
    ifstream file(path, ios::binary);
    if (!file) throw runtime_error("Cannot open " + path);
    Sha256 sha;
    array<char,65536> buffer;
    while (file.read(buffer.data(),buffer.size()) || file.gcount())
        sha.update(buffer.data(), file.gcount());
    if (file.bad() || !file.eof()) throw runtime_error("Cannot digest " + path);
    return sha.finish();
}

[[maybe_unused]] static string fingerprint(const string& path) {
    ostringstream out;
    out << hex << setfill('0');
    for (auto byte : calculate_checksum(path)) out << setw(2) << unsigned(byte);
    return out.str();
}

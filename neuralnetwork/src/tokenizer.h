#pragma once
#include "common.h"

constexpr auto normalization = "lowercase ASCII, split on non-alphanumeric except underscore";
constexpr auto tokenizerVersion = "builtin-1.0";
static std::vector<std::string> tokenizer(const std::string& input) {
    std::vector<std::string> tokens;
    std::string word;
    for (unsigned char c : input) {
        if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_')
            word += static_cast<char>(c);
        else if (!word.empty()) {
            tokens.push_back(word);
            word.clear();
        }
    }
    if (!word.empty()) tokens.push_back(word);
    return tokens;
}

#pragma once
#include "tokenizer.h"

/*
╔══════════════════════════════════════════════════════════════════╗
║                                                                  ║
║                  E M B E D D I N G   L A Y E R                   ║
║                    Token Vector Representation                   ║
║                                                                  ║
╠══════════════════════════════════════════════════════════════════╣
║                                                                  ║
║                        Xᵢₜ = E[Tᵢₜ]                              ║
║                                                                  ║
║                  Xᵢₜₖ = E[Tᵢₜ][k]                                ║
║                                                                  ║
╠══════════════════════════════════════════════════════════════════╣
║                                                                  ║
║     N    →  Number of input sentences                            ║
║     L    →  Maximum sequence length                              ║
║     V    →  Vocabulary size including PAD and UNK                ║
║     D    →  Embedding dimension                                  ║
║                                                                  ║
║     T    →  Token ID matrix                    [N × L]           ║
║     E    →  Embedding weight matrix            [V × D]           ║
║     X    →  Embedded input tensor              [N × L × D]       ║
║                                                                  ║
╠══════════════════════════════════════════════════════════════════╣
║                                                                  ║
║     Token ID 0        :  PAD — Frozen zero vector                ║
║     Token ID 1        :  UNK — Unknown token                     ║
║     Token ID 2+       :  Vocabulary tokens                       ║
║                                                                  ║
║     Input Shape       :  400 × L                                 ║
║     Output Shape      :  400 × L × 16                            ║
║     Embedding Size    :  16                                      ║
║     Total Parameters  :  V × 16                                  ║
║     Trainable Params  :  0 (frozen)                              ║
║                                                                  ║
╚══════════════════════════════════════════════════════════════════╝
*/


class Embeddings{
public:
unordered_map<string,int>labelVocab;
unordered_map<string,int>vocabulary;
vector<vector<double>>embeddingTable;
int maxl=0;
vector<vector<int>>bigTable;
vector<vector<vector<double>>>embeddinglookup;
void createClassLabels(){
vector<string>labels={"CI_CD","IAM_SECURITY","OTHER","MONITORING","NETWORK_SECURITY","VULNERABILITY"};
int n=labels.size();
for(int i=0;i<n;i++){
  labelVocab[labels[i]]=i;
}
}

// Keep the original first-400 training split. Text may contain quoted commas.
void load_training_rows(const string& path) {
    ifstream input(path);
    string line;
    if (!getline(input, line) || (line != "text,label" && line != "text,label\r"))
        throw runtime_error("Expected a text,label CSV at " + path);
    while (bigTable.size() < 400 && getline(input, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const auto comma = line.rfind(',');
        if (comma == string::npos || !labelVocab.count(line.substr(comma+1)))
            throw runtime_error("Invalid CSV row " + to_string(bigTable.size()+2));
        string text = line.substr(0, comma);
        if (text.size() >= 2 && text.front() == '"' && text.back() == '"') {
            text = text.substr(1, text.size()-2);
            for (size_t i=0; (i=text.find("\"\"",i)) != string::npos; ++i)
                text.erase(i,1);
        }
        vector<int> row;
        for (const auto& token : tokenizer(text)) {
            auto it = vocabulary.emplace(token, int(vocabulary.size())+2).first;
            row.push_back(it->second);
        }
        if (row.empty()) throw runtime_error("Empty token sequence");
        maxl = max(maxl, int(row.size()));
        row.push_back(labelVocab.at(line.substr(comma+1)));
        bigTable.push_back(std::move(row));
    }
    if (input.bad()) throw runtime_error("CSV read failed");
    for (auto& row : bigTable) row.insert(row.end()-1, maxl+1-row.size(), 0);
}
void createEmbeddingTable(int dimensions, uint32_t seed){
embeddingTable.assign(1,vector<double>(dimensions,0.0));
std::mt19937 gen(seed);
std::uniform_real_distribution<double>range(-1,1);
for(size_t ID=1;ID<vocabulary.size()+2;ID++){
vector<double>embedd;
for(int i=0;i<dimensions;i++){
  embedd.push_back(range(gen));
}
embeddingTable.push_back(embedd);
 }
return;
  } 


void embedding_lookup(){
int n=bigTable.size();
int i=0;
while(i<n){
size_t j=0;
vector<vector<double>>lookup_matrix;
// The last element is the class label, even for unpadded rows.
while(j + 1 < bigTable[i].size() && bigTable[i][j]!=0){
  int lookup_token = bigTable[i][j];
  lookup_matrix.push_back(embeddingTable[lookup_token]);
  j++;
}
   embeddinglookup.push_back(lookup_matrix);
   i++;
}

}

};

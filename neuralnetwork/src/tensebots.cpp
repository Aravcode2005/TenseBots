#include <bits/stdc++.h>
#include <openssl/evp.h>
#include <unistd.h>
#ifdef TENSEBOTS_EXTERNAL_TOKENIZER
#include "tokenizer.h"
constexpr auto normalization = "external:tokenizer.h";
constexpr auto tokenizerVersion = "external-unspecified";
#else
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
#endif
#ifndef TENSEBOTS_GIT_COMMIT
#define TENSEBOTS_GIT_COMMIT ""
#endif
#include <Eigen/Dense>
#include <chrono>
#include <cstdint>
using namespace std;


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
        bigTable.push_back(move(row));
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

                                                                            
/*
╔══════════════════════════════════════════════════════════════════╗
║                                                                  ║
║                      T E N S E B O T S                           ║
║                          O R I O N                               ║
║                                                                  ║
╠══════════════════════════════════════════════════════════════════╣
║                                                                  ║
║              BIDIRECTIONAL GATED RECURRENT UNIT                  ║
║                           [ BiGRU ]                              ║
║                                                                  ║
║                  Input Dimension    : 16                         ║
║                  Hidden Dimension   : 32                         ║
║                  Output Dimension   : 64                         ║
║                  Parameters         : 9,408                      ║
║                                                                  ║
╠══════════════════════════════════════════════════════════════════╣
║                    BiGRU STARTS FROM HERE                        ║
╚══════════════════════════════════════════════════════════════════╝
*/                                                                            
                                                                            

struct GRUCache {
    Eigen::VectorXd xt, h_prev, rt, zt, h_candidate, ht;
};

class BIGRU {
public:
vector<vector<GRUCache>> cache;
int outerdim;
int innerdim;
Eigen::MatrixXd Ur,Wr;
Eigen::VectorXd h_prev,br;
Eigen::MatrixXd Uz,Wz;
Eigen::VectorXd bz;
Eigen::MatrixXd dWr,dUr;
Eigen::VectorXd dbr;
Eigen::MatrixXd dWz, dUz;
Eigen::VectorXd dbz;
Eigen::MatrixXd dWh, dUh;
Eigen::VectorXd dbh;
Eigen::MatrixXd Uh,Wh;
Eigen::VectorXd bh;
BIGRU(int a,int b){
    outerdim=a;
    innerdim=b;
    double scaleW=sqrt(6.0/(outerdim+innerdim));
    double scaleU=sqrt(6.0/(outerdim+outerdim));
    Ur=Eigen::MatrixXd::Random(outerdim,outerdim)*scaleU;
    Wr=Eigen::MatrixXd::Random(outerdim,innerdim)*scaleW;
    h_prev=Eigen::VectorXd::Zero(outerdim);
    br=Eigen::VectorXd::Zero(outerdim);
    Uz=Eigen::MatrixXd::Random(outerdim,outerdim)*scaleU;
    Wz=Eigen::MatrixXd::Random(outerdim,innerdim)*scaleW;
    bz=Eigen::VectorXd::Zero(outerdim);
    Uh=Eigen::MatrixXd::Random(outerdim,outerdim)*scaleU;
    Wh=Eigen::MatrixXd::Random(outerdim,innerdim)*scaleW;
    bh=Eigen::VectorXd::Zero(outerdim);
    dWr = Eigen::MatrixXd::Zero(outerdim, innerdim);
    dUr = Eigen::MatrixXd::Zero(outerdim, outerdim);
    dbr = Eigen::VectorXd::Zero(outerdim);
   dWz = Eigen::MatrixXd::Zero(outerdim, innerdim);
   dUz = Eigen::MatrixXd::Zero(outerdim, outerdim);
   dbz = Eigen::VectorXd::Zero(outerdim);
   dWh = Eigen::MatrixXd::Zero(outerdim, innerdim);
   dUh = Eigen::MatrixXd::Zero(outerdim, outerdim);
   dbh = Eigen::VectorXd::Zero(outerdim);
    
}
double sigmoid(double x){
    return 1.0/(1.0+exp(-x));
}

Eigen::VectorXd reset_gate(const Eigen::VectorXd& xt){

    Eigen::VectorXd R=Wr*xt;
    Eigen::VectorXd X=Ur*h_prev;
    Eigen::VectorXd Y=X+br;
    Eigen::VectorXd Z=R+Y;

    for(int i=0;i<Z.size();i++){
        Z[i]=sigmoid(Z[i]);
    }

    return Z;
}

Eigen::VectorXd update_gate(const Eigen::VectorXd& xt){

    Eigen::VectorXd A=Wz*xt;
    Eigen::VectorXd B=Uz*h_prev;
    Eigen::VectorXd C=bz;
    Eigen::VectorXd Z=A+B+C;

    for(int i=0;i<Z.size();i++){
        Z[i]=sigmoid(Z[i]);
    }

    return Z;
}

vector<Eigen::VectorXd>forward_pass(vector<vector<vector<double>>>&embeddingLookup)
{
    int n=embeddingLookup.size();
    cache.resize(n);
    vector<Eigen::VectorXd>forward_outputs;
    for(int i=0;i<n;i++){
        h_prev.setZero();
        cache[i].clear();
        const auto& rowelement = embeddingLookup[i];

        for(size_t j=0;j<rowelement.size();j++){

            Eigen::VectorXd xt=Eigen::Map<const Eigen::VectorXd>(
                rowelement[j].data(),rowelement[j].size()
            );

            GRUCache temp;
            temp.xt = xt;
            temp.h_prev = h_prev;
            temp.rt = reset_gate(xt);
            temp.zt = update_gate(xt);
            temp.h_candidate = (Wh * xt + Uh * temp.rt.cwiseProduct(h_prev) + bh).array().tanh();
            temp.ht = temp.zt.cwiseProduct(h_prev)
                    + (Eigen::VectorXd::Ones(outerdim) - temp.zt).cwiseProduct(temp.h_candidate);
            cache[i].push_back(temp);
            h_prev = temp.ht;
        }
       
       forward_outputs.push_back(h_prev);

    }
 return forward_outputs;
}

vector<Eigen::VectorXd>backward_pass(vector<vector<vector<double>>>&embeddingLookup)
{
    int n=embeddingLookup.size();
    cache.resize(n);
    vector<Eigen::VectorXd>backward_outputs;
    for(int i=0;i<n;i++){
        h_prev.setZero();
        cache[i].clear();
        const auto& rowelement = embeddingLookup[i];

        for(int j=static_cast<int>(rowelement.size())-1;j>=0;j--){

            Eigen::VectorXd xt=Eigen::Map<const Eigen::VectorXd>(
                rowelement[j].data(),rowelement[j].size()
            );

            GRUCache temp;
            temp.xt = xt;
            temp.h_prev = h_prev;
            temp.rt = reset_gate(xt);
            temp.zt = update_gate(xt);
            temp.h_candidate = (Wh * xt + Uh * temp.rt.cwiseProduct(h_prev) + bh).array().tanh();
            temp.ht = temp.zt.cwiseProduct(h_prev)
                    + (Eigen::VectorXd::Ones(outerdim) - temp.zt).cwiseProduct(temp.h_candidate);
            cache[i].push_back(temp);
            h_prev = temp.ht;
        }

       backward_outputs.push_back(h_prev);

    }

return backward_outputs;
}
 
void BPTT(const vector<Eigen::VectorXd>& hidden_gradients, int offset)
{   dWr.setZero();
    dUr.setZero();
    dbr.setZero();

    dWz.setZero();
    dUz.setZero();
    dbz.setZero();

    dWh.setZero();
    dUh.setZero();
    dbh.setZero();

    for(size_t i=0; i<cache.size(); i++){
        Eigen::VectorXd dh_t = hidden_gradients[i].segment(offset, outerdim);
        int T = static_cast<int>(cache[i].size());
        for(int t=T-1; t>=0; t--){
            Eigen::VectorXd dZt = dh_t.cwiseProduct(cache[i][t].h_prev - cache[i][t].h_candidate);
            Eigen::VectorXd zt=cache[i][t].zt;
            Eigen::VectorXd ones =Eigen::VectorXd::Ones(outerdim);
            Eigen::VectorXd dA = dZt.cwiseProduct(zt).cwiseProduct(ones-zt);
            Eigen::VectorXd dCandidate=dh_t.cwiseProduct(ones-zt);
            Eigen::VectorXd candidate =cache[i][t].h_candidate;
            Eigen::VectorXd tanh_derivative=ones-candidate.cwiseProduct(candidate);
            Eigen::VectorXd dAh=dCandidate.cwiseProduct(tanh_derivative);
            Eigen::VectorXd dq = Uh.transpose()*dAh;
            Eigen::VectorXd dr_t=dq.cwiseProduct(cache[i][t].h_prev);
            Eigen::VectorXd rt = cache[i][t].rt;
            Eigen::VectorXd dAr = dr_t.cwiseProduct(rt).cwiseProduct(ones-rt);
            dWr +=dAr * cache[i][t].xt.transpose();
            dUr +=dAr * cache[i][t].h_prev.transpose();
            dbr +=dAr;
            dWz += dA * cache[i][t].xt.transpose(); 
            dUz += dA * cache[i][t].h_prev.transpose();
            dbz += dA;
            Eigen::VectorXd reset_hidden= rt.cwiseProduct(cache[i][t].h_prev);
            dWh += dAh * cache[i][t].xt.transpose();
            dUh += dAh * reset_hidden.transpose();
            dbh += dAh;
            Eigen::VectorXd dh1 = dh_t.cwiseProduct(zt);
            Eigen::VectorXd dh2 = Uz.transpose()*dA;
            Eigen::VectorXd dh3 = Ur.transpose()*dAr;
            Eigen::VectorXd dh4 = dq.cwiseProduct(rt);
            Eigen::VectorXd d_hprev=dh1+dh2+dh3+dh4;
            dh_t=d_hprev;            
        }
    }
}
void updateWeights(double step)
{
    for(int i=0;i<Wr.rows();i++){
        for(int j=0;j<Wr.cols();j++){
            Wr(i,j)-=step*dWr(i,j);
        }
    }

    for(int i=0;i<Ur.rows();i++){
        for(int j=0;j<Ur.cols();j++){
            Ur(i,j)-=step*dUr(i,j);
        }
    }

    for(int i=0;i<br.size();i++){
        br(i)-=step*dbr(i);
    }
    for(int i=0;i<Wz.rows();i++){
        for(int j=0;j<Wz.cols();j++){
            Wz(i,j)-=step*dWz(i,j);
        }
    }

    for(int i=0;i<Uz.rows();i++){
        for(int j=0;j<Uz.cols();j++){
            Uz(i,j)-=step*dUz(i,j);
        }
    }

    for(int i=0;i<bz.size();i++){
        bz(i)-=step*dbz(i);
    }
    for(int i=0;i<Wh.rows();i++){
        for(int j=0;j<Wh.cols();j++){
            Wh(i,j)-=step*dWh(i,j);
        }
    }

    for(int i=0;i<Uh.rows();i++){
        for(int j=0;j<Uh.cols();j++){
            Uh(i,j)-=step*dUh(i,j);
        }
    }

    for(int i=0;i<bh.size();i++){
        bh(i)-=step*dbh(i);
    }

}

};
/*
╔══════════════════════════════════════════════════════════════════╗
║                                                                  ║
║                      D E N S E   L A Y E R                       ║
║                     Fully Connected Layer                        ║
║                                                                  ║
╠══════════════════════════════════════════════════════════════════╣
║                                                                  ║
║                         Y = W · h + b                            ║
║                                                                  ║
║                     63                                           ║
║              Yᵢ  =  Σ   Wᵢⱼ · hⱼ + bᵢ                            ║
║                     j=0                                          ║
║                                                                  ║
╠══════════════════════════════════════════════════════════════════╣
║                                                                  ║
║     h    →  Concatenated BiGRU hidden state     [64 × 1]         ║
║     W    →  Trainable weight matrix             [6 × 64]         ║
║     b    →  Trainable bias vector               [6 × 1]          ║
║     Y    →  Raw classification logits           [6 × 1]          ║
║                                                                  ║
║     Matrix Operation  :  (6 × 64)(64 × 1) + (6 × 1)              ║
║     Input Dimension   :  64                                      ║
║     Output Dimension  :  6                                       ║
║     Total Weights     :  384                                     ║
║     Total Biases      :  6                                       ║
║     Total Parameters  :  390                                     ║
║                                                                  ║
╚══════════════════════════════════════════════════════════════════╝
*/
class Denselayer{
public:

int classes;
int BIGRUSIZE;
Eigen::MatrixXd W;
Eigen::VectorXd b;
Denselayer(int x,int y){
classes=x;
BIGRUSIZE=y;
W=Eigen::MatrixXd::Random(classes,BIGRUSIZE)*0.1;
b=Eigen::VectorXd::Zero(classes);
}
vector<Eigen::VectorXd>dense_layer(vector<Eigen::VectorXd>&arr)
{

vector<Eigen::VectorXd>logits;
for(size_t i=0;i<arr.size();i++)
{
Eigen::VectorXd h = arr[i];
Eigen::VectorXd logit= W*h + b; 
logits.push_back(logit);
}
return logits;
}

};


/*
╔══════════════════════════════════════════════════════════════════╗
║                                                                  ║
║                    S O F T M A X   L A Y E R                     ║
║                                                                  ║
╠══════════════════════════════════════════════════════════════════╣
║                                                                  ║
║                   exp(zᵢ - max(z))                               ║
║          Pᵢ  =  ───────────────────────────────                  ║
║                    Σⱼ exp(zⱼ - max(z))                           ║
║                                                                  ║
╠══════════════════════════════════════════════════════════════════╣
║                                                                  ║
║     zᵢ       →  Raw logit of the current class                   ║
║     zⱼ       →  Raw logit of each class                          ║
║     max(z)   →  Maximum logit for numerical stability            ║
║     Pᵢ       →  Predicted probability of class i                 ║
║                                                                  ║
║     Input Dimension        :  6 × 1                              ║
║     Output Dimension       :  6 × 1                              ║
║     Trainable Parameters   :  0                                  ║
║     Output Range           :  (0, 1)                             ║
║     Probability Sum        :  Σ Pᵢ = 1                           ║
║                                                                  ║
╚══════════════════════════════════════════════════════════════════╝
*/

class Softmax {

public:

double maxis(Eigen::VectorXd&arr){
double maxi=-DBL_MAX;
for(Eigen::Index i=0;i<arr.size() ;i++){
maxi=max(maxi,arr[i]);
}
return maxi;
}

vector<Eigen::VectorXd>softmax(vector<Eigen::VectorXd>&arr)
{
vector<Eigen::VectorXd>cutemax;

for(size_t i=0;i<arr.size();i++){

Eigen::VectorXd z =arr[i];   
double maxie = maxis(z);
Eigen::VectorXd currprob(z.size());
double sumex=0.0;

for(int k=0;k<z.size();k++)
{
sumex+=exp(z[k]-maxie);
}

for(int k=0;k<z.size();k++)
{
double Pi = exp(z[k]-maxie)/sumex;
currprob[k]=Pi;
} 
cutemax.push_back(currprob);
}

return cutemax;
}


};

/*_________________________________________________________________
║                                                                  ║
║                    CROSS-ENTROPY   L A Y E R                     ║
╠ ══════════════════════════════════════════════════════════════════
*/

class CEL
{
public:
double cross_entropy_loss(vector<vector<int>>&bigTable,vector<Eigen::VectorXd>&probablities){
double total_loss=0.0;
for(size_t i=0;i<probablities.size();i++){
    int label=bigTable[i].back();
    double p=probablities[i][label];
    total_loss+=-log(max(p,1e-15));
}
double mean_loss=total_loss/probablities.size();
return mean_loss;
}

};

class BACK_PROP
{
public:
int ROWS;
int COLS;
vector<vector<int>>OHE;
vector<Eigen::VectorXd>dz;
Eigen::MatrixXd DW;
Eigen::VectorXd DB;
vector<Eigen::VectorXd>DH;
BACK_PROP(int x,int y){
ROWS=x;
COLS=y;
vector<vector<int>>k(x,vector<int>(y,0));
vector<Eigen::VectorXd>deez(ROWS, Eigen::VectorXd::Zero(COLS));
OHE=k;
dz=deez;
}
void createOHE(vector<vector<int>>&table){
for(size_t i=0;i<table.size();i++){
  vector<int>row=table[i];
  int label=row.back();
  OHE[i].assign(COLS, 0);
  OHE[i][label]=1;
}

}
void DEEZ(vector<Eigen::VectorXd>&arr){
int m=arr[0].size();
for(size_t i=0;i<arr.size();i++){
  Eigen::VectorXd row=arr[i];
  int j=0;
  while(j<m){
   double element = row[j];
   dz[i][j]=element-OHE[i][j];
   j++;
  }
}

}

void dw(vector<Eigen::VectorXd>&h){
DW = Eigen::MatrixXd::Zero(COLS, h[0].size());
for(size_t i=0;i<dz.size();i++){
Eigen::RowVectorXd k=h[i].transpose();
DW+=dz[i]*k;
}
DW/=dz.size();
}

void db(){
DB = Eigen::VectorXd::Zero(COLS);
for(size_t i=0;i<dz.size();i++){
DB+=dz[i];
}
DB/=dz.size();
}

void dH(Eigen::MatrixXd&W){
DH.resize(dz.size());
for(size_t i=0;i<dz.size();i++){
  DH[i] = W.transpose()*dz[i];
  DH[i]/=dz.size();
}

}

};


class GRADIENT_CLIPPING {
public:
vector<double>clipped;
void clip0(const Eigen::MatrixXd& DW , const Eigen::VectorXd& DB)
{
 
   for(int i=0; i<DW.rows(); i++){
    for(int j=0; j<DW.cols(); j++){
        clipped.push_back(DW(i,j));
    }
  }
 
    for(int i=0; i<DB.size(); i++){
    clipped.push_back(DB(i));
   }


}
void clip1(const Eigen::MatrixXd& dWr,
    const Eigen::MatrixXd& dUr,
    const Eigen::VectorXd& dbr,
    const Eigen::MatrixXd& dWz,
    const Eigen::MatrixXd& dUz,
    const Eigen::VectorXd& dbz,
    const Eigen::MatrixXd& dWh,
    const Eigen::MatrixXd& dUh,
    const Eigen::VectorXd& dbh
)
{


  for(int i=0; i<dWr.rows(); i++){
        for(int j=0; j<dWr.cols(); j++){
            clipped.push_back(dWr(i,j));
        }
    }

    for(int i=0; i<dUr.rows(); i++){
        for(int j=0; j<dUr.cols(); j++){
            clipped.push_back(dUr(i,j));
        }
    }

    for(int i=0; i<dbr.size(); i++){
        clipped.push_back(dbr(i));
    }

    for(int i=0; i<dWz.rows(); i++){
        for(int j=0; j<dWz.cols(); j++){
            clipped.push_back(dWz(i,j));
        }
    }

    for(int i=0; i<dUz.rows(); i++){
        for(int j=0; j<dUz.cols(); j++){
            clipped.push_back(dUz(i,j));
        }
    }

    for(int i=0; i<dbz.size(); i++){
        clipped.push_back(dbz(i));
    }

    for(int i=0; i<dWh.rows(); i++){
        for(int j=0; j<dWh.cols(); j++){
            clipped.push_back(dWh(i,j));
        }
    }

    for(int i=0; i<dUh.rows(); i++){
        for(int j=0; j<dUh.cols(); j++){
            clipped.push_back(dUh(i,j));
        }
    }

    for(int i=0; i<dbh.size(); i++){
        clipped.push_back(dbh(i));
    }  
   
}

double clip2()
{

double s=0;

for(size_t i=0;i<clipped.size();i++) 
{
   s+=(clipped[i]*clipped[i]);
}

return pow(s,0.5);
}

};



using Digest = array<unsigned char,32>;
static Digest calculate_checksum(const string& path) {
    ifstream file(path, ios::binary);
    if (!file) throw runtime_error("Cannot open " + path);
    unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(), EVP_MD_CTX_free);
    if (!ctx || EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr) != 1)
        throw runtime_error("SHA-256 initialization failed");
    array<char,65536> buffer;
    while (file.read(buffer.data(),buffer.size()) || file.gcount()) {
        if (EVP_DigestUpdate(ctx.get(),buffer.data(),file.gcount()) != 1)
            throw runtime_error("SHA-256 update failed");
    }
    Digest digest{};
    if (file.bad() || !file.eof() || EVP_DigestFinal_ex(ctx.get(),digest.data(),nullptr) != 1)
        throw runtime_error("Cannot digest " + path);
    return digest;
}

static string fingerprint(const string& path) {
    ostringstream out;
    out << hex << setfill('0');
    for (auto byte : calculate_checksum(path)) out << setw(2) << unsigned(byte);
    return out.str();
}

// Write beside the destination so a failed save preserves the last checkpoint.
struct TemporaryFile {
    string path;
    explicit TemporaryFile(const string& target) : path(target + ".tmp.XXXXXX") {
        int fd = mkstemp(path.data());
        if (fd == -1) throw runtime_error("Cannot create temporary file for " + target);
        close(fd);
    }
    ~TemporaryFile() { if (!path.empty()) std::remove(path.c_str()); }
};

class model_checkpoint {


public:
string filepath;

model_checkpoint(string fp)
{
  filepath=fp;
}

void save_fileheader(ofstream& file){
 char magicnumber[4]={'T','S','N','B'};
 uint32_t format_version=1;
 string model_version="v0.1.0";
 uint32_t length = model_version.size();
 uint64_t timestamp=std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
 uint32_t tensor_count=21;
 uint8_t data_type = 1;
 uint8_t storage_order=1;
    file.write(magicnumber, sizeof(magicnumber));
    file.write(reinterpret_cast<const char*>(&format_version),sizeof(format_version));
    file.write(reinterpret_cast<const char*>(&length),sizeof(length));
    file.write(model_version.data(), length);
    file.write(reinterpret_cast<const char*>(&timestamp),sizeof(timestamp));
    file.write(reinterpret_cast<const char*>(&tensor_count),sizeof(tensor_count));
    file.write(reinterpret_cast<const char*>(&data_type),sizeof(data_type));
    file.write(reinterpret_cast<const char*>(&storage_order),sizeof(storage_order));
}

void save_architecture_metadata(ofstream& file,uint32_t embedding_dim,uint32_t hidden_dim,uint32_t num_directions,uint32_t num_layers,uint32_t dense_input_dim,uint32_t num_classes,uint32_t vocabulary_size,uint32_t max_sequence_length)
{ 
   string architecture="BiGRU";
   uint32_t length = architecture.size();
   file.write(reinterpret_cast<const char*>(&length),sizeof(length));
   file.write(architecture.data(), length);
   file.write(reinterpret_cast<const char*>(&embedding_dim),sizeof(embedding_dim));
   file.write(reinterpret_cast<const char*>(&hidden_dim),sizeof(hidden_dim));
   file.write(reinterpret_cast<const char*>(&num_directions),sizeof(num_directions)); 
   file.write(reinterpret_cast<const char*>(&num_layers),sizeof(num_layers));
   file.write(reinterpret_cast<const char*>(&dense_input_dim),sizeof(dense_input_dim));
   file.write(reinterpret_cast<const char*>(&num_classes),sizeof(num_classes));
   file.write(reinterpret_cast<const char*>(&vocabulary_size),sizeof(vocabulary_size));
   file.write(reinterpret_cast<const char*>(&max_sequence_length),sizeof(max_sequence_length));

}

void save_training_metadata(
    ofstream& file,
    uint32_t epoch,
    double learning_rate,
    double train_loss,
    double train_accuracy,
    optional<double> validation_loss,
    optional<double> validation_accuracy,
    double clipping_threshold,
    const string& optimizer,
    uint32_t batch_size,
    uint64_t random_seed,
    const string& dataset_fingerprint,
    const string& git_commit)
{
    file.write(reinterpret_cast<const char*>(&epoch),
               sizeof(epoch));

    file.write(reinterpret_cast<const char*>(&learning_rate),
               sizeof(learning_rate));

    file.write(reinterpret_cast<const char*>(&train_loss),
               sizeof(train_loss));

    file.write(reinterpret_cast<const char*>(&train_accuracy),
               sizeof(train_accuracy));

    uint8_t has_loss = validation_loss.has_value();
    file.write(reinterpret_cast<const char*>(&has_loss),
               sizeof(has_loss));

    if(has_loss){
        file.write(reinterpret_cast<const char*>(&validation_loss.value()),
                   sizeof(double));
    }

    uint8_t has_accuracy = validation_accuracy.has_value();
    file.write(reinterpret_cast<const char*>(&has_accuracy),
               sizeof(has_accuracy));

    if(has_accuracy){
        file.write(reinterpret_cast<const char*>(&validation_accuracy.value()),
                   sizeof(double));
    }

    file.write(reinterpret_cast<const char*>(&clipping_threshold),
               sizeof(clipping_threshold));

    uint32_t length = optimizer.size();

    file.write(reinterpret_cast<const char*>(&length), sizeof(length));
    file.write(optimizer.data(), length);

    file.write(reinterpret_cast<const char*>(&batch_size),
               sizeof(batch_size));

    file.write(reinterpret_cast<const char*>(&random_seed),
               sizeof(random_seed));

    length = dataset_fingerprint.size();

    file.write(reinterpret_cast<const char*>(&length), sizeof(length));
    file.write(dataset_fingerprint.data(), length);

    length = git_commit.size();

    file.write(reinterpret_cast<const char*>(&length), sizeof(length));
    file.write(git_commit.data(), length);
}
void save_tensors(
    ofstream& file,
    const string& name,
    const Eigen::MatrixXd& tensor)
{
    uint32_t name_length = name.size();
    uint32_t rows = tensor.rows();
    uint32_t cols = tensor.cols();
    uint64_t data_size = tensor.size() * sizeof(double);

    file.write(reinterpret_cast<const char*>(&name_length),
               sizeof(name_length));

    file.write(name.data(), name_length);

    file.write(reinterpret_cast<const char*>(&rows),
               sizeof(rows));

    file.write(reinterpret_cast<const char*>(&cols),
               sizeof(cols));

    file.write(reinterpret_cast<const char*>(&data_size),
               sizeof(data_size));

    file.write(reinterpret_cast<const char*>(tensor.data()),
               data_size);
}
void save_tokenpreprocessing(
    ofstream& file,
    const unordered_map<string,int>& vocabulary,
    const unordered_map<string,int>& labelVocab,
    uint32_t padding_token_id,
    uint32_t unknown_token_id,
    const string& padding_direction,
    const string& truncation_policy,
    const string& normalization_rules,
    const string& tokenizer_version)
{
    uint32_t vocabulary_size = vocabulary.size();

    file.write(reinterpret_cast<const char*>(&vocabulary_size),
               sizeof(vocabulary_size));

    for(const auto& it : vocabulary){
        uint32_t length = it.first.size();
        uint32_t id = it.second;

        file.write(reinterpret_cast<const char*>(&length),
                   sizeof(length));

        file.write(it.first.data(), length);

        file.write(reinterpret_cast<const char*>(&id),
                   sizeof(id));
    }

    uint32_t label_size = labelVocab.size();

    file.write(reinterpret_cast<const char*>(&label_size),
               sizeof(label_size));

    for(const auto& it : labelVocab){
        uint32_t length = it.first.size();
        uint32_t id = it.second;

        file.write(reinterpret_cast<const char*>(&length),
                   sizeof(length));

        file.write(it.first.data(), length);

        file.write(reinterpret_cast<const char*>(&id),
                   sizeof(id));
    }

    file.write(reinterpret_cast<const char*>(&padding_token_id),
               sizeof(padding_token_id));

    file.write(reinterpret_cast<const char*>(&unknown_token_id),
               sizeof(unknown_token_id));

    uint32_t length = padding_direction.size();
    file.write(reinterpret_cast<const char*>(&length), sizeof(length));
    file.write(padding_direction.data(), length);
    length = truncation_policy.size();
    file.write(reinterpret_cast<const char*>(&length), sizeof(length));
    file.write(truncation_policy.data(), length);
    length = normalization_rules.size();

    file.write(reinterpret_cast<const char*>(&length), sizeof(length));
    file.write(normalization_rules.data(), length);

    length = tokenizer_version.size();

    file.write(reinterpret_cast<const char*>(&length), sizeof(length));
    file.write(tokenizer_version.data(), length);
}


void save_integrity(
    ofstream& file,
    const array<unsigned char,32>& checksum)
{
    file.write(reinterpret_cast<const char*>(checksum.data()),
               checksum.size());
}

void save_model(
    const Embeddings& e1,
    const BIGRU& fwd,
    const BIGRU& bwd,
    const Denselayer& D,
    uint32_t epoch,
    double learning_rate,
    double train_loss,
    double train_accuracy,
    optional<double> validation_loss,
    optional<double> validation_accuracy,
    double clipping_threshold,
    const string& optimizer,
    uint32_t batch_size,
    uint64_t random_seed,
    const string& dataset_fingerprint,
    const string& git_commit,
    uint32_t padding_token_id,
    uint32_t unknown_token_id,
    const string& padding_direction,
    const string& truncation_policy,
    const string& normalization_rules,
    const string& tokenizer_version)
{
    TemporaryFile tmp(filepath);
    ofstream file;
    file.exceptions(ios::failbit | ios::badbit);
    file.open(tmp.path, ios::binary | ios::trunc);
    save_fileheader(file);
    save_architecture_metadata(
        file,
        fwd.innerdim,
        fwd.outerdim,
        2,
        1,
        D.W.cols(),
        D.classes,
        e1.embeddingTable.size(),
        e1.maxl
    );
    save_training_metadata(
        file,
        epoch,
        learning_rate,
        train_loss,
        train_accuracy,
        validation_loss,
        validation_accuracy,
        clipping_threshold,
        optimizer,
        batch_size,
        random_seed,
        dataset_fingerprint,
        git_commit
    );
    save_tensors(file, "fwd.Wr", fwd.Wr);
    save_tensors(file, "fwd.Ur", fwd.Ur);
    save_tensors(file, "fwd.br", fwd.br);
    save_tensors(file, "fwd.Wz", fwd.Wz);
    save_tensors(file, "fwd.Uz", fwd.Uz);
    save_tensors(file, "fwd.bz", fwd.bz);
    save_tensors(file, "fwd.Wh", fwd.Wh);
    save_tensors(file, "fwd.Uh", fwd.Uh);
    save_tensors(file, "fwd.bh", fwd.bh);
    save_tensors(file, "bwd.Wr", bwd.Wr);
    save_tensors(file, "bwd.Ur", bwd.Ur);
    save_tensors(file, "bwd.br", bwd.br);
    save_tensors(file, "bwd.Wz", bwd.Wz);
    save_tensors(file, "bwd.Uz", bwd.Uz);
    save_tensors(file, "bwd.bz", bwd.bz);
    save_tensors(file, "bwd.Wh", bwd.Wh);
    save_tensors(file, "bwd.Uh", bwd.Uh);
    save_tensors(file, "bwd.bh", bwd.bh);
    save_tensors(file, "dense.W", D.W);
    save_tensors(file, "dense.b", D.b);
    Eigen::MatrixXd embedding_matrix(
        e1.embeddingTable.size(),
        fwd.innerdim
    );

    for(size_t i=0;i<e1.embeddingTable.size();i++){
        for(int j=0;j<fwd.innerdim;j++){
            embedding_matrix(i,j)=e1.embeddingTable[i][j];
        }
    }

    save_tensors(file, "embedding.weight", embedding_matrix);
    save_tokenpreprocessing(
        file,
        e1.vocabulary,
        e1.labelVocab,
        padding_token_id,
        unknown_token_id,
        padding_direction,
        truncation_policy,
        normalization_rules,
        tokenizer_version
    );
    file.flush();
    save_integrity(file, calculate_checksum(tmp.path));
    file.close();
    filesystem::rename(tmp.path, filepath);
    tmp.path.clear();
    cout << "Model saved successfully: " << filepath << '\n';
}

};

class load_model 
{
    
    public:
    string filepath;
    char magicnumber[4];
    uint32_t format_version;
    uint32_t model_version_length;
    string model_version;
    uint64_t timestamp;
    uint32_t tensor_count;
    uint8_t data_type;
    uint8_t storage_order;
    uint32_t architecture_length;
    string architecture;
    uint32_t embedding_dim;
    uint32_t hidden_dim;
    uint32_t num_directions;
    uint32_t num_layers;
    uint32_t dense_input_dim;
    uint32_t num_classes;
    uint32_t vocabulary_size;
    uint32_t max_sequence_length;
    uint32_t epoch;
    double learning_rate;
    double train_loss;
    double train_accuracy;
    uint8_t has_loss;
    optional<double> validation_loss;
    uint8_t has_accuracy;
    optional<double> validation_accuracy;
    double clipping_threshold;
    uint32_t optimizer_length;
    string optimizer;
    uint32_t batch_size;
    uint64_t random_seed;
    uint32_t fingerprint_length;
    string dataset_fingerprint;
    uint32_t git_commit_length;
    string git_commit;
    uint32_t vocabulary_count;
    unordered_map<string, int> vocabulary;
    uint32_t label_count;
    unordered_map<string, int> labelVocab;
    uint32_t padding_token_id;
    uint32_t unknown_token_id;
    uint32_t padding_direction_length;
    string padding_direction;
    uint32_t truncation_policy_length;
    string truncation_policy;
    uint32_t normalization_rules_length;
    string normalization_rules;
    uint32_t tokenizer_version_length;
    string tokenizer_version;
    array<unsigned char, 32> checksum;
    unordered_map<string,Eigen::MatrixXd> tensors;
    load_model(string fp) : filepath(fp) {}

void load_fileheader(ifstream& file)
{
    // Populate the members used by later sections.
    file.read(magicnumber, sizeof(magicnumber));
    file.read(reinterpret_cast<char*>(&format_version), sizeof(format_version));
    if (memcmp(magicnumber, "TSNB", 4) || format_version != 1)
        throw runtime_error("Expected TSNB v1");

    file.read(reinterpret_cast<char*>(&model_version_length), sizeof(model_version_length));
    if (model_version_length > 1048576) throw runtime_error("Invalid model_version length");
    model_version.resize(model_version_length);
    file.read(model_version.data(), model_version_length);
    file.read(reinterpret_cast<char*>(&timestamp), sizeof(timestamp));
    file.read(reinterpret_cast<char*>(&tensor_count), sizeof(tensor_count));
    file.read(reinterpret_cast<char*>(&data_type), sizeof(data_type));
    file.read(reinterpret_cast<char*>(&storage_order), sizeof(storage_order));
    if (tensor_count != 21 || data_type != 1 || storage_order != 1)
        throw runtime_error("Unsupported tensor count, dtype or storage order");
}

void load_architecture_metadata(ifstream& file)
{
    file.read(reinterpret_cast<char*>(&architecture_length), sizeof(architecture_length));

    if (architecture_length > 1048576) throw runtime_error("Invalid architecture length");
    architecture.resize(architecture_length);
    file.read(architecture.data(), architecture_length);

    file.read(reinterpret_cast<char*>(&embedding_dim), sizeof(embedding_dim));
    file.read(reinterpret_cast<char*>(&hidden_dim), sizeof(hidden_dim));
    file.read(reinterpret_cast<char*>(&num_directions), sizeof(num_directions));
    file.read(reinterpret_cast<char*>(&num_layers), sizeof(num_layers));
    file.read(reinterpret_cast<char*>(&dense_input_dim), sizeof(dense_input_dim));
    file.read(reinterpret_cast<char*>(&num_classes), sizeof(num_classes));
    file.read(reinterpret_cast<char*>(&vocabulary_size), sizeof(vocabulary_size));
    file.read(reinterpret_cast<char*>(&max_sequence_length), sizeof(max_sequence_length));
}


void load_training_metadata(ifstream& file)
{
    file.read(reinterpret_cast<char*>(&epoch), sizeof(epoch));
    file.read(reinterpret_cast<char*>(&learning_rate), sizeof(learning_rate));
    file.read(reinterpret_cast<char*>(&train_loss), sizeof(train_loss));
    file.read(reinterpret_cast<char*>(&train_accuracy), sizeof(train_accuracy));
    file.read(reinterpret_cast<char*>(&has_loss), sizeof(has_loss));
    validation_loss.reset();
    if(has_loss)
    {
        double loss;
        file.read(reinterpret_cast<char*>(&loss), sizeof(loss));
        validation_loss = loss;
    }
    file.read(reinterpret_cast<char*>(&has_accuracy), sizeof(has_accuracy));
    validation_accuracy.reset();
    if(has_accuracy)
    {
        double accuracy;
        file.read(reinterpret_cast<char*>(&accuracy), sizeof(accuracy));
        validation_accuracy = accuracy;
    }
    file.read(reinterpret_cast<char*>(&clipping_threshold), sizeof(clipping_threshold));
    file.read(reinterpret_cast<char*>(&optimizer_length), sizeof(optimizer_length));
    if (optimizer_length > 1048576) throw runtime_error("Invalid optimizer length");
    optimizer.resize(optimizer_length);
    file.read(optimizer.data(), optimizer_length);
    file.read(reinterpret_cast<char*>(&batch_size), sizeof(batch_size));
    file.read(reinterpret_cast<char*>(&random_seed), sizeof(random_seed));
    file.read(reinterpret_cast<char*>(&fingerprint_length), sizeof(fingerprint_length));
    if (fingerprint_length > 1048576) throw runtime_error("Invalid dataset_fingerprint length");
    dataset_fingerprint.resize(fingerprint_length);
    file.read(dataset_fingerprint.data(), fingerprint_length);
    file.read(reinterpret_cast<char*>(&git_commit_length), sizeof(git_commit_length));
    if (git_commit_length > 1048576) throw runtime_error("Invalid git_commit length");
    git_commit.resize(git_commit_length);
    file.read(git_commit.data(), git_commit_length);
}
void load_tensors(ifstream& file)
{
    tensors.clear();
    map<string, pair<uint32_t,uint32_t>> shapes;
    for (string prefix : {"fwd.", "bwd."})
        for (string gate : {"r", "z", "h"}) {
            shapes[prefix+"W"+gate] = {hidden_dim, embedding_dim};
            shapes[prefix+"U"+gate] = {hidden_dim, hidden_dim};
            shapes[prefix+"b"+gate] = {hidden_dim, 1};
        }
    shapes["dense.W"] = {num_classes, dense_input_dim};
    shapes["dense.b"] = {num_classes, 1};
    shapes["embedding.weight"] = {vocabulary_size, embedding_dim};
    for(uint32_t i = 0; i < tensor_count; i++)
    {
        uint32_t name_length;
        string name;
        uint32_t rows;
        uint32_t cols;
        uint64_t data_size;

        file.read(reinterpret_cast<char*>(&name_length), sizeof(name_length));

        if (name_length > 1048576) throw runtime_error("Invalid name length");
        name.resize(name_length);
        file.read(name.data(), name_length);

        file.read(reinterpret_cast<char*>(&rows), sizeof(rows));
        file.read(reinterpret_cast<char*>(&cols), sizeof(cols));
        file.read(reinterpret_cast<char*>(&data_size), sizeof(data_size));

        if(!shapes.count(name) || tensors.count(name) || shapes.at(name) != make_pair(rows, cols) ||
           rows > 1000000 || cols > 1024 ||
           data_size != uint64_t(rows) * cols * sizeof(double))
            throw runtime_error("Invalid tensor dimensions");

        Eigen::MatrixXd tensor(rows, cols);

        file.read(reinterpret_cast<char*>(tensor.data()), data_size);

        if (!tensor.allFinite()) throw runtime_error("Nonfinite tensor " + name);
        tensors[name] = move(tensor);
    }
}

void load_tokenpreprocessing(ifstream& file)
{
    file.read(reinterpret_cast<char*>(&vocabulary_count), sizeof(vocabulary_count));

    if (vocabulary_count != vocabulary_size - 2) throw runtime_error("Wrong vocabulary count");
    vocabulary.clear();
    labelVocab.clear();
    unordered_set<uint32_t> ids;
    for(uint32_t i = 0; i < vocabulary_count; i++)
    {
        uint32_t length;
        string token;
        uint32_t id;

        file.read(reinterpret_cast<char*>(&length), sizeof(length));

        if (length > 1048576) throw runtime_error("Invalid token length");
        token.resize(length);
        file.read(token.data(), length);

        file.read(reinterpret_cast<char*>(&id), sizeof(id));

        if (id < 2 || id >= vocabulary_size || !ids.insert(id).second ||
            !vocabulary.emplace(token, id).second) throw runtime_error("Invalid token");
    }

    file.read(reinterpret_cast<char*>(&label_count), sizeof(label_count));

    if (label_count != num_classes) throw runtime_error("Wrong label count");
    ids.clear();
    for(uint32_t i = 0; i < label_count; i++)
    {
        uint32_t length;
        string label;
        uint32_t id;
        file.read(reinterpret_cast<char*>(&length), sizeof(length));
        if (length > 1048576) throw runtime_error("Invalid label length");
        label.resize(length);
        file.read(label.data(), length);
        file.read(reinterpret_cast<char*>(&id), sizeof(id));
        if (id >= num_classes || !ids.insert(id).second ||
            !labelVocab.emplace(label, id).second) throw runtime_error("Invalid label");
    }
    file.read(reinterpret_cast<char*>(&padding_token_id), sizeof(padding_token_id));
    file.read(reinterpret_cast<char*>(&unknown_token_id), sizeof(unknown_token_id));
    file.read(reinterpret_cast<char*>(&padding_direction_length), sizeof(padding_direction_length));
    if (padding_direction_length > 1048576) throw runtime_error("Invalid padding_direction length");
    padding_direction.resize(padding_direction_length);
    file.read(padding_direction.data(), padding_direction_length);
    file.read(reinterpret_cast<char*>(&truncation_policy_length), sizeof(truncation_policy_length));
    if (truncation_policy_length > 1048576) throw runtime_error("Invalid truncation_policy length");
    truncation_policy.resize(truncation_policy_length);
    file.read(truncation_policy.data(), truncation_policy_length);
    file.read(reinterpret_cast<char*>(&normalization_rules_length), sizeof(normalization_rules_length));
    if (normalization_rules_length > 1048576) throw runtime_error("Invalid normalization_rules length");
    normalization_rules.resize(normalization_rules_length);
    file.read(normalization_rules.data(), normalization_rules_length);
    file.read(reinterpret_cast<char*>(&tokenizer_version_length), sizeof(tokenizer_version_length));
    if (tokenizer_version_length > 1048576) throw runtime_error("Invalid tokenizer_version length");
    tokenizer_version.resize(tokenizer_version_length);
    file.read(tokenizer_version.data(), tokenizer_version_length);
}
void load_integrity(ifstream& file)
{
    file.read(reinterpret_cast<char*>(checksum.data()), checksum.size());
}

void load_Model()
{
    ifstream file(filepath, ios::binary);
    if (!file) throw runtime_error("Cannot open checkpoint " + filepath);
    file.exceptions(ios::failbit | ios::badbit);
    const char* section = "checksum";
    try {
        file.seekg(0, ios::end);
        const streamoff length = file.tellg();
        if (length < 32 || length > 256*1024*1024)
            throw runtime_error("Checkpoint outside supported size range (32 bytes to 256 MiB)");
        file.seekg(0);
        vector<unsigned char> payload(length - 32);
        file.read(reinterpret_cast<char*>(payload.data()), payload.size());
        load_integrity(file);
        Digest actual{};
        if (EVP_Digest(payload.data(), payload.size(), actual.data(), nullptr,
                       EVP_sha256(), nullptr) != 1 || actual != checksum)
            throw runtime_error("Checkpoint checksum mismatch");
        file.seekg(0);
        section = "header";
        load_fileheader(file);
        section = "architecture";
        load_architecture_metadata(file);
        if (architecture != "BiGRU" || embedding_dim != 16 || hidden_dim != 32 ||
            num_directions != 2 || num_layers != 1 || dense_input_dim != 64 ||
            num_classes != 6 || vocabulary_size < 2 || vocabulary_size > 1000000)
            throw runtime_error("Unsupported BiGRU architecture");
        section = "training metadata";
        load_training_metadata(file);
        section = "tensors";
        load_tensors(file);
        section = "token preprocessing";
        load_tokenpreprocessing(file);
        if (file.tellg() != length - 32)
            throw runtime_error("Unexpected offset before checksum");
    } catch (const ios_base::failure& e) {
        throw runtime_error(string("Read failed in ") + section + " (" + filepath + "): " + e.what());
    }
}
};

static void inspect_model(const string& path)
{
    load_model model(path);
    model.load_Model();
    cout << "Architecture: "      << model.architecture << endl;
    cout << "Epoch: "             << model.epoch << endl;
    cout << "Training Loss: "     << model.train_loss << endl;
    cout << "Training Accuracy: " << model.train_accuracy << endl;
    cout << "Tensor Count: "      << model.tensors.size() << endl;
    cout << "Vocabulary Size: "   << model.vocabulary.size() << endl;
    cout << setprecision(17);
    cout << "First Weight: "     << model.tensors.at("fwd.Wr")(0,0) << endl;
}

int main(int argc, char** argv)
try {
    if (argc == 1 || string(argv[1]) == "--load") {
        if (argc > 3) throw runtime_error("Usage: tensebots --load [model.bin]");
        inspect_model(argc == 3 ? argv[2] : "model.bin");
        return 0;
    }
    if (string(argv[1]) != "--train" || argc > 5)
        throw runtime_error("Usage: tensebots --load [model.bin] or --train [CSV [epochs [output.bin]]]");
    --argc;
    ++argv;
    const string dataset = argc > 1 ? argv[1] : "../data/tensebots_intent_500.csv";
    const string output = argc > 3 ? argv[3] : "trained.bin";
    if (filesystem::exists(output) && filesystem::equivalent(dataset,output))
        throw runtime_error("Output would overwrite dataset");
    const string count = argc > 2 ? argv[2] : "1000";
    int epochs = 0;
    auto parsed = from_chars(count.data(), count.data()+count.size(), epochs);
    if (parsed.ec != errc{} || parsed.ptr != count.data()+count.size() || epochs < 1)
        throw runtime_error("Expected positive integer epoch count");
    constexpr uint32_t seed = 42;
    constexpr double threshold = 1.0;
    srand(seed); // Eigen::Random uses std::rand.
    const auto datasetHash = fingerprint(dataset);
    model_checkpoint checkpoint(output);
    ios_base::sync_with_stdio(false);
    cin.tie(nullptr);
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

    inspect_model(output);
    return 0;
} 
catch (const exception& e) {
    cerr << "TenseBots failed: " << e.what() << '\n';
    return 1;
}

#include <bits/stdc++.h>
#include "tokenizer.h"
#include <Eigen/Dense>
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
║     Trainable Params  :  (V - 1) × 16                            ║
║                                                                  ║
╚══════════════════════════════════════════════════════════════════╝
*/


class Embeddings{
public:
unordered_map<string,int>labelVocab;
unordered_map<string,int>vocabulary;
unordered_map<string,bool>mapped;
unordered_map<string,bool>mappedex;
vector<vector<double>>embeddingTable;
int maxl=0;
vector<vector<int>>bigTable;
vector<vector<vector<double>>>embeddinglookup;
void createClassLabels(){
vector<string>labels={"CI_CD","IAM_SECURITY","OTHER","MONITORING","NETWORK_SECURITY","VULNERABILITY"};
int n=labels.size();
for(int i=0;i<n;i++){
  labelVocab[labels[i]]=i;
  mappedex[labels[i]]=true;
}
return;
}
void createEmbeddings(string filePath){ 
ifstream f(filePath);
if(!f.is_open()){
  cout << "Error loading the data" << endl;
  return;
}
//cout << "Data loaded , now creating the embeddings......."<< endl;
string line="";
int counter=2;
int x=0;
while(x<=400 && getline(f,line)){
    if(x==0){
     x++;
     continue;
    }
    string currline=line;
    if(currline.size()!=0 && currline[currline.size()-1]=='\r'){
       currline.pop_back();
    }
    int n=currline.size();
    int i=n-1;
    string label="";
    while(i>=0 && currline[i]!=','){
        label+=currline[i];
        i--;
   }
   reverse(label.begin(),label.end());
   if(labelVocab.count(label)==0){
       x++;
       continue;
   }
string remaining= currline.substr(0,i);
  vector<string>textids=tokenizer(remaining);
    maxl=max(maxl,(int)textids.size());
    for(int i=0;i<textids.size();i++){
        if(!mapped[textids[i]]){
           mapped[textids[i]]=true;
           vocabulary[textids[i]]=counter;
           counter++;
        }
    }
  x++;
 } 
 return;
 }

 void createbigTable(string path){
   ifstream f(path);
   if(!f.is_open()){
    cout << "Failure opening the file"<< endl;
    return;
   }  
   int i=0;
   string line="";
   while(i<=400 && getline(f,line)){
    if(i==0){
       i++;
      continue;
     }
    string currline=line;
    if(!currline.empty() && currline[currline.size()-1]=='\r'){
        currline.pop_back();
    }
    int n=currline.size();       
    int j=n-1;
    string label="";
    while(j>=0 && currline[j]!=','){
        label+=currline[j];
        j--;
   }
   reverse(label.begin(),label.end());
   vector<int>row;
   string remaining = currline.substr(0,j);
   vector<string>textids=tokenizer(remaining);
    for(int k=0;k<textids.size();k++){
    if(vocabulary.count(textids[k])==0){
       row.push_back(1);
       continue;
   }
     row.push_back(vocabulary[textids[k]]);
   }
   
     while(row.size()<maxl){
         row.push_back(0);
      }
      if(labelVocab.count(label)==0){
          i++;
         continue;
      }
     row.push_back(labelVocab[label]);
     bigTable.push_back(row);    
     i++;
 }
 return;
}
void createEmbeddingTable(int dimensions){
embeddingTable.assign(1,vector<double>(dimensions,0.0));
std::random_device rd;
std::mt19937 gen(rd());
std::uniform_real_distribution<double>range(-1,1);
for(int ID=1;ID<vocabulary.size()+2;ID++){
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
int j=0;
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

Eigen::VectorXd candidate_hidden_state(const Eigen::VectorXd& xt){

    Eigen::VectorXd R=Wh*xt;
    Eigen::VectorXd X=Uh*(reset_gate(xt).cwiseProduct(h_prev));
    Eigen::VectorXd Y=bh;
    Eigen::VectorXd Z=R+X+Y;

    for(int i=0;i<Z.size();i++){
        Z[i]=tanh(Z[i]);
    }

    return Z;
}

Eigen::VectorXd final_hidden_state(const Eigen::VectorXd& xt){

    const Eigen::VectorXd zt = update_gate(xt);
    Eigen::VectorXd R=zt.cwiseProduct(h_prev);
    Eigen::VectorXd X=Eigen::VectorXd::Ones(outerdim)-zt;
    Eigen::VectorXd Y=X.cwiseProduct(candidate_hidden_state(xt));
    Eigen::VectorXd Z=R+Y;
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

        for(int j=0;j<rowelement.size();j++){

            Eigen::VectorXd xt=Eigen::Map<const Eigen::VectorXd>(
                rowelement[j].data(),rowelement[j].size()
            );

            GRUCache temp;
            temp.xt = xt;
            temp.h_prev = h_prev;
            temp.rt = reset_gate(xt);
            temp.zt = update_gate(xt);
            temp.h_candidate = candidate_hidden_state(xt);
            temp.ht = final_hidden_state(xt);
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
            temp.h_candidate = candidate_hidden_state(xt);
            temp.ht = final_hidden_state(xt);
            cache[i].push_back(temp);
            h_prev = temp.ht;
        }

       backward_outputs.push_back(h_prev);

    }

return backward_outputs;
}
 
void BPTT(const vector<Eigen::VectorXd>& DH, int offset)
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
        Eigen::VectorXd dh_t = DH[i].segment(offset, outerdim);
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
for(int i=0;i<arr.size();i++)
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
for(int i=0 ; i<arr.size() ;i++){
maxi=max(maxi,arr[i]);
}
return maxi;
}

vector<Eigen::VectorXd>softmax(vector<Eigen::VectorXd>&arr)
{
vector<Eigen::VectorXd>cutemax;

for(int i=0;i<arr.size();i++){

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
for(int i=0;i<probablities.size();i++){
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
for(int i=0;i<table.size();i++){
  vector<int>row=table[i];
  int label=row.back();
  OHE[i].assign(COLS, 0);
  OHE[i][label]=1;
}

}
void DEEZ(vector<Eigen::VectorXd>&arr,vector<vector<int>>&table){
int n=arr.size();
int m=arr[0].size();
for(int i=0;i<arr.size();i++){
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
for(int i=0;i<dz.size();i++){
Eigen::RowVectorXd k=h[i].transpose();
DW+=dz[i]*k;
}
DW/=dz.size();
}

void db(){
DB = Eigen::VectorXd::Zero(COLS);
for(int i=0;i<dz.size();i++){
DB+=dz[i];
}
DB/=dz.size();
}

void dH(Eigen::MatrixXd&W){
DH.resize(dz.size());
for(int i=0 ; i < dz.size();i++){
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

for(int i=0 ;i < clipped.size();i++) 
{
   s+=(clipped[i]*clipped[i]);
}

return pow(s,0.5);
}

};


int main() {
    ios_base::sync_with_stdio(false);
    cin.tie(nullptr);
    Embeddings e1;
    e1.createClassLabels();
    e1.createEmbeddings("./data/tensebots_intent_500.csv");
    e1.createbigTable("./data/tensebots_intent_500.csv");
    auto& bigTablex = e1.bigTable;
    if (bigTablex.empty()) {
        cerr << "No valid examples loaded.\n";
        return 1;
    }
    e1.createEmbeddingTable(16);
    e1.embedding_lookup();
    auto& ori_lookup_nn = e1.embeddinglookup;
    BIGRU fwd(32, 16);
    BIGRU bwd(32, 16);
    Denselayer D(6, 64);
    Softmax S;
    CEL C1;
    BACK_PROP fx(static_cast<int>(bigTablex.size()), D.classes);
    fx.createOHE(bigTablex);
    constexpr int epochs = 5000;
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

            cout << "Epoch " << epoch
                 << " | Train loss " << loss
                 << " | Train accuracy "
                 << 100.0 * correct / compressed.size()
                 << "%\n";
        }

        if (epoch == epochs)
            break;
        fx.DEEZ(compressed, bigTablex);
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
        double scale;
        if(gradex<=1){
           scale=1;
        }
        else
        {
        scale=1/gradex;
        }
        D.W -= (learning_rate*scale) * fx.DW;
        D.b -= (learning_rate*scale) * fx.DB;
        fwd.updateWeights(learning_rate*scale);
        bwd.updateWeights(learning_rate*scale);
    }

    return 0;
}

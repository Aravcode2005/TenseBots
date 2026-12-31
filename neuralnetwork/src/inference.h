#pragma once
#include "tokenizer.h"
#include "gru.h"
#include "layers.h"

class IX
{
public:
int outerdim;
int innerdim;
IX(int a , int b)
{
  outerdim=a;
  innerdim=b;
}

vector<string>itokenizer(string userinput)
{
vector<string>t_arr=tokenizer(userinput);
  return t_arr;
}

vector<int>ivocab(unordered_map<string,int>&vocab,vector<string>&t_arr)
{
  vector<int>i_store;
  for(size_t i=0;i<t_arr.size();i++)
  {    
      if(vocab.count(t_arr[i])!=0){
      i_store.push_back(vocab.at(t_arr[i]));
    }
     else 
       {
       i_store.push_back(1);
       }

  }
  return i_store;
}
vector<vector<vector<double>>>iembeddings(vector<vector<double>>&embeddingTable,vector<int>&i_store)
{
vector<vector<double>>embeddex;
for(size_t i=0 ; i < i_store.size();i++)
{
    embeddex.push_back(embeddingTable.at(i_store[i]));
}
vector<vector<vector<double>>>i_embedd;
i_embedd.push_back(embeddex);
return i_embedd;
}

vector<Eigen::VectorXd>iGRU(vector<vector<vector<double>>>&i_embedd,BIGRU&fwd,BIGRU&bwd)
{       
   auto i_fwd=fwd.forward_pass(i_embedd);
   auto i_bwd=bwd.backward_pass(i_embedd);
   vector<Eigen::VectorXd> BIGRUCELL(i_embedd.size());
        for (size_t i = 0; i < BIGRUCELL.size(); ++i) 
        {
            BIGRUCELL[i].resize(64);
            BIGRUCELL[i] << i_fwd[i], i_bwd[i];
        }
    return BIGRUCELL;
}

vector<Eigen::VectorXd>ids(vector<Eigen::VectorXd>&BIGRUCELL,Denselayer&D,Softmax&S)
{
    vector<Eigen::VectorXd>dx=D.dense_layer(BIGRUCELL);
    vector<Eigen::VectorXd>PROBABLITY=S.softmax(dx);
    return PROBABLITY;
}

string imax(vector<Eigen::VectorXd>&p,unordered_map<string,int>&labelVocab){
int maxidx=0;
double maxvalue=-DBL_MAX;
  for(int i=0 ; i <p[0].size();i++){
    if(p[0][i]>maxvalue){
      maxvalue=p[0][i];
       maxidx=i;
     }
   }
string FINAL_LABEL;
for(auto&it:labelVocab){
  if(it.second==maxidx){
     FINAL_LABEL=it.first;
      break;
    }
}
cout << "Confidence:" << maxvalue*100 << "%" << endl;
return FINAL_LABEL;
}

string inference(
    string&userinput,
    unordered_map<string,int>& vocab,
    unordered_map<string,int>& labelVocab,
    vector<vector<double>>& embeddingTable,
    BIGRU& fwd,
    BIGRU& bwd,
    Denselayer& D,
    Softmax& S)
{
    auto tokens = itokenizer(userinput);
    if(tokens.empty()){
        throw runtime_error("Empty input");
     }
    auto token_ids = ivocab(vocab, tokens);
    auto embeddings = iembeddings(embeddingTable, token_ids);
    auto hidden = iGRU(embeddings, fwd, bwd);
    auto probabilities = ids(hidden, D, S);
    auto INTENT = imax(probabilities, labelVocab);
    return INTENT;
}

};

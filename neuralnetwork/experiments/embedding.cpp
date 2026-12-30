#include <bits/stdc++.h>
#include "../src/tokenizer.h"
using namespace std;
class Embeddings{
public:
unordered_map<string,int>labelVocab;
unordered_map<string,int>vocabulary;
unordered_map<string,bool>mapped;
unordered_map<string,bool>mappedex;
vector<vector<double>>embeddingTable;
int maxl=0;
vector<vector<int>>bigTable;
vector<vector<vector<int>>>embeddinglookup;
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
for(int ID=1;ID<vocabulary.size()+2;ID++){
vector<double>embedd;
std::random_device rd;
std::mt19937 gen(rd());
std::uniform_real_distribution<double>range(-1,1);
for(int i=0;i<dimensions;i++){
  embedd.push_back(range(gen));
}
embeddingTable.push_back(embedd);
 }
return;
  } 
};

void embedding_lookup(){
int n=bigTable.size();
int i=0;
while(i<n){
int j=0;
vector<vector<int>>lookup_matrix;
while(j<bigTable[i].size() && bigTable[i][j]!=0){
  int lookup_token = bigTable[i][j];
  lookup_matrix.push_back(embeddingTable[lookup_token]);
  j++;
}
   embeddinglookup.push_back(lookup_matrix);
   i++;
}
int main(){
ios_base::sync_with_stdio(0);
cin.tie(0);
cout.tie(0);


Embeddings e1;
e1.createClassLabels();
e1.createEmbeddings("./data/tensebots_intent_500.csv");
unordered_map<string,int>mapex=e1.vocabulary;
e1.createbigTable("./data/tensebots_intent_500.csv");
vector<vector<int>>bigTablex=e1.bigTable;
e1.createEmbeddingTable(2);  
int paddinglength=e1.maxl;
vector<vector<double>>embeddex=e1.embeddingTable;
e1.embedding_lookup();
vector<vector<vector<int>>>ori_lookup_nn=e1.embeddinglookup;
cout << endl;
return 0;
}



#include <bits/stdc++.h>
using namespace std;
bool isValid(char x){
  if( x>='A' && x <='Z' ||  x>='a' && x<='z' || x>='0' && x<='9'){
         return true;
   }
return false;
}
vector<string>tokenizer(string text){
   int n=text.size();
   int i=0;
   vector<string>tokens;
  while(i<n){
    if(isValid(text[i])){
       int j=i;
       string tokenex="";
       while(j<n && isValid(text[j]) ){
          tokenex+=text[j];
          j++;
      }
      tokens.push_back(tokenex);
      i=j;
    }
  i++;
 }
vector<string>normalized;
for (int x=0;x<tokens.size();x++){
   string word=tokens[x];
   string curr="";
   for(int y=0;y<word.size();y++){
    curr+=tolower(word[y]);
   }
  normalized.push_back(curr);
}
return normalized;
}


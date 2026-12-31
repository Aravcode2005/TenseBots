#pragma once
#include "common.h"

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

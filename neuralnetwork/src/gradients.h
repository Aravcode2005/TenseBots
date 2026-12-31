#pragma once
#include "common.h"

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

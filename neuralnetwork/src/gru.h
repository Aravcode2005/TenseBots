#pragma once
#include "common.h"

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

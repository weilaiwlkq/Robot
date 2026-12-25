#include <stdint.h>
void scan(int64_t n,double gamma,double tau,const double*r,const double*t,const double*d,const double*v,const double*nv,double*delta,double*adv,double*design){
 double next_adv=0.0,next_design=0.0;
 for(int64_t i=n-1;i>=0;--i){
  delta[i]=(r[i]+((gamma*nv[i])*(1.0-t[i])))-v[i];
  adv[i]=delta[i]+(((gamma*tau)*next_adv)*(1.0-d[i]));
  design[i]=r[i]+(next_design*(1.0-d[i]));
  next_adv=adv[i];next_design=design[i];
 }
}

// host test of: banded LU (no pivot) of the paper's matrix, recurrence coefficients, chunked solve vs sequential
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
using namespace std;
static vector<double> Ap, b; static long N;
static double coef(long g,int d,long n){ long col=g+d-3; return (col<0||col>=n)?0.0:Ap[col*7+d]; }
static inline void rec_step(const double*rc,long i,double in,double&s0,double&s1,double&s2){
  const double*q=rc+4*i; double t=fma(-q[3],s2,fma(-q[2],s1,q[0]*in)); double o=fma(-q[1],s0,t); s2=s1;s1=s0;s0=o; }
static inline void amap(const double*M,const double*f,double&x0,double&x1,double&x2){
  double y0=fma(M[2],x2,fma(M[1],x1,fma(M[0],x0,f[0]))), y1=fma(M[5],x2,fma(M[4],x1,fma(M[3],x0,f[1]))), y2=fma(M[8],x2,fma(M[7],x1,fma(M[6],x0,f[2]))); x0=y0;x1=y1;x2=y2; }
int main(int argc,char**argv){
  N=atol(argv[1]); long lo=atol(argv[2]), n=atol(argv[3]); long Lc=atol(argv[4]);
  FILE*f=fopen(argv[5],"rb"); Ap.resize(N*7); b.resize(N); fread(Ap.data(),8,N*7,f); fread(b.data(),8,N,f); fclose(f);
  auto a=[&](long i,long j)->double{ if(j<0||j>=n||labs(j-i)>3) return 0; return coef(lo+i,(int)(j-i+3),N); };
  vector<double> Lb(3*n,0), Ub(4*n,0);
  auto L=[&](long i,long k)->double&{ return Lb[(i-k-1)*n+i]; }; auto U=[&](long i,long j)->double&{ return Ub[(j-i)*n+i]; };
  for(long i=0;i<n;i++){
    for(long k=max(0L,i-3);k<i;k++){ double s=a(i,k); for(long m=max(0L,i-3);m<k;m++) if(k-m<=3) s-=L(i,m)*U(m,k); L(i,k)=s/U(k,k); }
    for(long j=i;j<=min(n-1,i+3);j++){ double s=a(i,j); for(long m=max(0L,j-3);m<i;m++) s-=L(i,m)*U(m,j); U(i,j)=s; } }
  vector<double> rc[2]; rc[0].assign(4*n,0); rc[1].assign(4*n,0);
  for(long i=0;i<n;i++){ rc[0][4*i]=1; for(int d=1;d<=3;d++) rc[0][4*i+d]= i-d>=0? L(i,i-d):0; }
  for(long r=0;r<n;r++){ long i=n-1-r; double u=U(i,i); rc[1][4*r]=1/u; for(int d=1;d<=3;d++) rc[1][4*r+d]= i+d<n? U(i,i+d)/u:0; }
  // sequential solve
  auto seq=[&](int k,const vector<double>&in,vector<double>&out){ double s0=0,s1=0,s2=0; for(long i=0;i<n;i++){ long vi=k?n-1-i:i; rec_step(rc[k].data(),i,in[vi],s0,s1,s2); out[vi]=s0; } };
  vector<double> z(b.begin()+lo,b.begin()+lo+n), w(n), y(n), w2(n), y2(n);
  seq(0,z,w); seq(1,w,y);
  // chunked
  long nch=(n+Lc-1)/Lc; long Gp=(nch+255)/256, ngr=(nch+Gp-1)/Gp;
  vector<double> Phi[2],Psi[2];
  for(int k=0;k<2;k++){ Phi[k].assign(9*nch,0); Psi[k].assign(9*ngr,0);
    for(long c=0;c<nch;c++){ long s=c*Lc,e=min(n,s+Lc); for(int j=0;j<3;j++){ double st[3]={0,0,0}; st[j]=1; double s0=st[0],s1=st[1],s2=st[2];
        for(long i=s;i<e;i++) rec_step(rc[k].data(),i,0.0,s0,s1,s2); Phi[k][9*c+0+j]=s0; Phi[k][9*c+3+j]=s1; Phi[k][9*c+6+j]=s2; } }
    for(long g=0;g<ngr;g++){ double P[9]={1,0,0,0,1,0,0,0,1}; for(long c=g*Gp;c<min(nch,(g+1)*Gp);c++){ double Q[9]; const double*M=&Phi[k][9*c];
        for(int r=0;r<3;r++)for(int cc=0;cc<3;cc++) Q[3*r+cc]=M[3*r]*P[cc]+M[3*r+1]*P[3+cc]+M[3*r+2]*P[6+cc]; copy(Q,Q+9,P);} copy(P,P+9,&Psi[k][9*g]); } }
  auto chunk=[&](int k,const vector<double>&in,vector<double>&out){
    vector<double> phi(3*nch), st(3*nch), F(3*ngr), S(3*ngr);
    for(long c=0;c<nch;c++){ double s0=0,s1=0,s2=0; for(long i=c*Lc;i<min(n,c*Lc+Lc);i++){ long vi=k?n-1-i:i; rec_step(rc[k].data(),i,in[vi],s0,s1,s2);} phi[3*c]=s0;phi[3*c+1]=s1;phi[3*c+2]=s2; }
    for(long g=0;g<ngr;g++){ double x0=0,x1=0,x2=0; for(long c=g*Gp;c<min(nch,(g+1)*Gp);c++) amap(&Phi[k][9*c],&phi[3*c],x0,x1,x2); F[3*g]=x0;F[3*g+1]=x1;F[3*g+2]=x2; }
    { double y0=0,y1=0,y2=0; for(long g=0;g<ngr;g++){ S[3*g]=y0;S[3*g+1]=y1;S[3*g+2]=y2; amap(&Psi[k][9*g],&F[3*g],y0,y1,y2);} }
    for(long g=0;g<ngr;g++){ double x0=S[3*g],x1=S[3*g+1],x2=S[3*g+2]; for(long c=g*Gp;c<min(nch,(g+1)*Gp);c++){ st[3*c]=x0;st[3*c+1]=x1;st[3*c+2]=x2; amap(&Phi[k][9*c],&phi[3*c],x0,x1,x2);} }
    for(long c=0;c<nch;c++){ double s0=st[3*c],s1=st[3*c+1],s2=st[3*c+2]; for(long i=c*Lc;i<min(n,c*Lc+Lc);i++){ long vi=k?n-1-i:i; rec_step(rc[k].data(),i,in[vi],s0,s1,s2); out[vi]=s0; } } };
  chunk(0,z,w2); chunk(1,w2,y2);
  double dmax=0,ymax=0; for(long i=0;i<n;i++){ dmax=max(dmax,fabs(y2[i]-y[i])); ymax=max(ymax,fabs(y[i])); }
  // residual of local block: ||z - A_blk y|| / ||z||
  double rr=0,zz=0,yy=0; for(long i=0;i<n;i++){ double ax=0; for(long j=max(0L,i-3);j<=min(n-1,i+3);j++) ax+=a(i,j)*y[j]; rr+=(z[i]-ax)*(z[i]-ax); zz+=z[i]*z[i]; yy+=y[i]*y[i]; }
  printf("n=%ld Lc=%ld nch=%ld ngr=%ld  seq relres=%.3e ||y||=%.6f  max|chunk-seq|/max|y|=%.3e\n",n,Lc,nch,ngr,sqrt(rr/zz),sqrt(yy),dmax/ymax);
}

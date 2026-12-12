// glibc rand() (TYPE_3) re-implementation, writes the paper's A_hepta (n*7) and b (n) as doubles
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
static int32_t r[34]; static int idx; static uint32_t st[344+1];
static int32_t tbl[1<<20];
static uint32_t buf[31]; static int f, b_;
static void gsrand(unsigned seed){ int32_t s[34]; s[0]=seed; for(int i=1;i<31;i++){ long long w=(16807LL*s[i-1])%2147483647; if(w<0) w+=2147483647; s[i]=(int32_t)w;}
  // state is r[0..30]; front/rear pointers
  for(int i=0;i<31;i++) buf[i]=(uint32_t)s[i]; f=3; b_=0; // fptr = &state[SEP=3], rptr=&state[0]
  for(int i=0;i<310;i++){ buf[f]+=buf[b_]; f=(f+1)%31; b_=(b_+1)%31; } }
static int grand(void){ buf[f]+=buf[b_]; uint32_t res=buf[f]>>1; f=(f+1)%31; b_=(b_+1)%31; return (int)res; }
int main(int c,char**v){ long n=atol(v[1]); double*A=calloc(n*7,8),*b=malloc(n*8); gsrand(10);
 for(long i=0;i<n;i++) b[i]=grand()/(double)2147483647;
 for(long i=0;i<n;i++) for(int j=0;j<7;j++){ long hi=i+3-j; if(hi<0||hi>=n) continue; A[i*7+j]=grand()/(double)2147483647; }
 FILE*o=fopen(v[2],"wb"); fwrite(A,8,n*7,o); fwrite(b,8,n,o); fclose(o);
 srand(10); fprintf(stderr,"first glibc-emul rand after seed: check\n"); return 0; }

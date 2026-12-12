import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl, sys, time
n=int(sys.argv[1]) if len(sys.argv)>1 else 1000000
raw=np.fromfile(f"m{n//1000000}M.bin" if n>=1000000 else f"m{n}.bin")
Ah=raw[:7*n].reshape(n,7); b=raw[7*n:]
# A[row=i+3-j, col=i] = Ah[i,j]  -> diagonal offset (col-row) = j-3
diags=[]; offs=[]
for j in range(7):
    d=j-3   # col - row
    # entries for col i, row i-d ; scipy dia: data[k, col] for offset d
    data=Ah[:,j].copy()
    diags.append(data); offs.append(d)
A=sp.dia_matrix((np.array(diags),np.array(offs)),shape=(n,n)).tocsr()
def solve(Minv=None, acc=True, rule='P', maxit=1000, tol=1e-6, verbose=False):
    x=np.zeros(n); r=b.copy(); rh=b.copy(); p=np.zeros(n); v=np.zeros(n); t=np.zeros(n)
    rho=b@b; alpha=omega=1.0; beta=0.0; xn=0.0; bn=np.sqrt(b@b); hist=[]
    kP=None;kR=None
    for k in range(maxit):
        p=r+beta*(p-omega*v)
        ph=Minv(p) if Minv else p
        v=(v+A@ph) if acc else A@ph
        alpha=rho/(rh@v)
        s=r-alpha*v
        sh=Minv(s) if Minv else s
        t=(t+A@sh) if acc else A@sh
        tt=t@t; omega=(t@s)/tt if tt!=0 else 0.0
        x=x+alpha*ph+omega*sh
        r=s-omega*t
        rhon=rh@r; xnn=np.sqrt(x@x); rr=np.sqrt(r@r)/bn
        hist.append(rr)
        if kP is None and abs(xnn-xn)<1e-6: kP=k
        if kR is None and rr<tol: kR=k
        xn=xnn
        stop = (kP is not None) if rule=='P' else (kR is not None)
        if stop or not np.isfinite(rr): break
        beta=(rhon/rho)*(alpha/omega); rho=rhon
    true=np.linalg.norm(b-A@x)/bn
    return dict(kP=kP,kR=kR,it=k,xn=np.sqrt(x@x),rec=hist[-1],true=true,minrec=min(hist))
if __name__=="__main__":
    t0=time.time()
    print("paper  acc", solve(acc=True), time.time()-t0)
    print("std    noacc rule P", solve(acc=False))
    print("std    noacc rule R", solve(acc=False,rule='R'))
    dg=A.diagonal(); print("diag min/max", dg.min(), dg.max(), "rowsum offdiag mean", (abs(A).sum(1).A1-abs(dg)).mean())

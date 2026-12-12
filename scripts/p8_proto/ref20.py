from proto import *
import proto
def fixed(Minv, it=20):
    # exactly `it` iterations, no stopping test (GPU --fixed)
    x=np.zeros(n); r=b.copy(); rh=b.copy(); p=np.zeros(n); v=np.zeros(n); t=np.zeros(n)
    rho=b@b; alpha=omega=1.0; beta=0.0
    for k in range(it):
        p=r+beta*(p-omega*v); ph=Minv(p); v=A@ph; alpha=rho/(rh@v); s=r-alpha*v; sh=Minv(s); t=A@sh
        tt=t@t; omega=(t@s)/tt if tt!=0 else 0.0; x=x+alpha*ph+omega*sh; r=s-omega*t; rhon=rh@r
        beta=(rhon/rho)*(alpha/omega); rho=rhon
    return np.sqrt(x@x), np.linalg.norm(b-A@x)/np.linalg.norm(b)
dg=A.diagonal(); Dinv=1/dg; h=n//2
def blocks(P):
    cuts=[n*q//P for q in range(P+1)]; return [(cuts[q],cuts[q+1]) for q in range(P)]
def blockA(P): return [A[a:e,a:e].tocsr() for a,e in blocks(P)]
def lu(M): return spl.splu(M.tocsc(), permc_spec='NATURAL', diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
def isai_of(Ab):
    m=Ab.shape[0]; f=lu(Ab); L=f.L.tocsr(); U=f.U.tocsr()
    def sh_(x,d): y=np.zeros(m); y[d:]=x[:m-d]; return y
    def shp(x,d): y=np.zeros(m); y[:m-d]=x[d:]; return y
    L1=np.concatenate([[0],L.diagonal(-1)]); L2=np.concatenate([[0,0],L.diagonal(-2)]); L3=np.concatenate([[0,0,0],L.diagonal(-3)])
    m1=-L1; m2=-(m1*sh_(L1,1)+L2); m3=-(m2*sh_(L1,2)+m1*sh_(L2,1)+L3)
    ML=sp.diags([np.ones(m), m1[1:], m2[2:], m3[3:]],[0,-1,-2,-3],format='csr')
    U0=U.diagonal(); U1=np.concatenate([U.diagonal(1),[0]]); U2=np.concatenate([U.diagonal(2),[0,0]]); U3=np.concatenate([U.diagonal(3),[0,0,0]])
    q0=1/U0
    with np.errstate(all='ignore'):
        q1=-q0*U1/shp(U0,1); q1[m-1]=0; q2=-(q0*U2+q1*shp(U1,1))/shp(U0,2); q2[m-2:]=0; q3=-(q0*U3+q1*shp(U2,1)+q2*shp(U1,2))/shp(U0,3); q3[m-3:]=0
    MU=sp.diags([q0,q1[:-1],q2[:-2],q3[:-3]],[0,1,2,3],format='csr'); return (MU@ML).tocsr()
def blockwise(P, op):
    bl=blocks(P); ops=[op(Ab) for Ab in blockA(P)]
    return lambda z: np.concatenate([o(z[a:e]) for o,(a,e) in zip(ops,bl)])
def sweeps(Aop, Dv, m):
    def f(z):
        y=Dv*z
        for _ in range(m): y=y+Dv*(z-Aop(y))
        return y
    return f
rows=[]
for P in (1,2):
    rows.append(("none",P,lambda z:z))
    rows.append(("jacobi",P,lambda z:Dinv*z))
    rows.append(("bjs:2",P,blockwise(P, lambda Ab: sweeps(lambda y,Ab=Ab: Ab@y, 1/Ab.diagonal(), 2))))
    rows.append(("poly:2",P,sweeps(lambda y: A@y, Dinv, 2)))
    rows.append(("isai",P,blockwise(P, lambda Ab: (lambda G: (lambda z: G@z))(isai_of(Ab)))))
    rows.append(("ilu0",P,blockwise(P, lambda Ab: lu(Ab).solve)))
print("prec,gpus,xnorm20,relres20")
for nm,P,f in rows:
    xn,rr=fixed(f); print(f"{nm},{P},{xn:.6f},{rr:.6e}", flush=True)

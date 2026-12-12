from proto import *
dg=A.diagonal(); Dinv=1/dg
def lu_nopiv(M):
    return spl.splu(M.tocsc(), permc_spec='NATURAL', diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
res={}
def run(name, Minv, **kw):
    t0=time.time(); r=solve(Minv=Minv, **kw); print(f"{name:28s}", {k:(round(v,6) if isinstance(v,float) else v) for k,v in r.items()}, f"{time.time()-t0:.1f}s", flush=True)
for acc in (False, True):
    print("=== acc", acc)
    run("jacobi", lambda z: Dinv*z, acc=acc)
    lu=lu_nopiv(A); print("LU nnz L,U", lu.L.nnz, lu.U.nnz, "max|U diag| min", abs(lu.U.diagonal()).min())
    run("ilu0(full)=LU", lu.solve, acc=acc)
    h=n//2; B1=lu_nopiv(A[:h,:h]); B2=lu_nopiv(A[h:,h:])
    run("bj-exact 2 blocks", lambda z: np.concatenate([B1.solve(z[:h]),B2.solve(z[h:])]), acc=acc)
    for m in (1,2,4):
        def sweep(z,m=m):
            y=Dinv*z
            for _ in range(m): y=y+Dinv*(z-A@y)
            return y
        run(f"jacobi-sweep/neumann m={m}", sweep, acc=acc)

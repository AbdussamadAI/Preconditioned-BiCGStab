from proto import *
lu=spl.splu(A.tocsc(), permc_spec='NATURAL', diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
L=lu.L.tocsr(); U=lu.U.tocsr()
def sh(x,d): # x[i-d] aligned to i
    y=np.zeros(n); y[d:]=x[:n-d]; return y
def shp(x,d): # x[i+d]
    y=np.zeros(n); y[:n-d]=x[d:]; return y
L1=np.concatenate([[0],L.diagonal(-1)]); L2=np.concatenate([[0,0],L.diagonal(-2)]); L3=np.concatenate([[0,0,0],L.diagonal(-3)])
m1=-L1; m2=-(m1*sh(L1,1)+L2); m3=-(m2*sh(L1,2)+m1*sh(L2,1)+L3)
ML=sp.diags([np.ones(n), m1[1:], m2[2:], m3[3:]],[0,-1,-2,-3],format='csr')
U0=U.diagonal(); U1=np.concatenate([U.diagonal(1),[0]]); U2=np.concatenate([U.diagonal(2),[0,0]]); U3=np.concatenate([U.diagonal(3),[0,0,0]])
q0=1/U0; q1=-q0*U1/shp(U0,1); q1[n-1]=0
with np.errstate(all='ignore'):
  q2=-(q0*U2+q1*shp(U1,1))/shp(U0,2); q2[n-2:]=0
  q3=-(q0*U3+q1*shp(U2,1)+q2*shp(U1,2))/shp(U0,3); q3[n-3:]=0
MU=sp.diags([q0,q1[:-1],q2[:-2],q3[:-3]],[0,1,2,3],format='csr')
G=(MU@ML).tocsr(); print("G nnz/n", G.nnz/n, "max|G|", abs(G.data).max())
for acc in (False,True):
    r=solve(Minv=lambda z: G@z, acc=acc); print("isai acc",acc,r)

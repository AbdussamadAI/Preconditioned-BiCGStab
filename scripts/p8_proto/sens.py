from ref20 import *   # reuses fixed(), preconditioners (prints the 20-it table first)
import numpy as np
print("--- sensitivity: rel. change of ||x|| after k iterations when b is perturbed by 1e-15 (relative)")
b0=b.copy()
for nm,P,f in rows:
    if P!=1 or nm=="ilu0": continue
    out=[]
    for it in (1,2,3,5,10,20):
        proto_b=b0; 
        import proto as pr
        x1,_=fixed(f,it)
        b[:]=b0*(1+1e-15*np.sin(np.arange(n))); x2,_=fixed(f,it); b[:]=b0
        out.append(f"k={it}:{abs(x1-x2)/x1:.0e}")
    print(nm, " ".join(out), flush=True)
print("--- references at k = 2, 5")
for nm,P,f in rows:
    print(nm,P," ".join(f"k{it}: {fixed(f,it)[0]:.9f}" for it in (2,5)), flush=True)

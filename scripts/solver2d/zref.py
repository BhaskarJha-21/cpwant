import sys; sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from cpw2d_fdtdgrid import run
import numpy as np
lam=299792458.0/7e9*1e3/np.sqrt(4.4)
for nm,nl,g,s in (("dataset thirds",30,3,6),("verif thirds",40,4,8),("refB thirds",80,6,12)):
    d=0.2995/g
    for zf in (None,(3*d,3),(4*d,8),(6*d,12)):
        Z,e,n=run(g,s,True,res=lam/nl,zfine=zf)
        print("%-15s zfine %-22s Z0 %.2f eps %.3f"%(nm,str(None if zf is None else (round(zf[0],3),zf[1])),Z,e))

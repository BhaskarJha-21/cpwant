import sys; sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from cpw2d_fdtdgrid import run
import numpy as np
lam=299792458.0/7e9*1e3/np.sqrt(4.4)
cfg=[("l/20 g2 s4 edges",20,2,4,False),("l/30 g2 s4 edges",30,2,4,False),("l/30 g3 s6 edges",30,3,6,False),
("l/30 g3 s6 thirds DATASET",30,3,6,True),("l/40 g4 s8 edges",40,4,8,False),("l/40 g4 s8 thirds VERIF",40,4,8,True),
("l/50 g5 s10 edges",50,5,10,False),("l/60 g4 s8 edges",60,4,8,False),("l/80 g6 s12 edges REF A",80,6,12,False),("l/80 g6 s12 thirds REF B",80,6,12,True)]
for n,nl,g,s,th in cfg:
    Z,e,_=run(g,s,th,res=lam/nl); print("%-28s Z0 %.2f  eps %.3f"%(n,Z,e))

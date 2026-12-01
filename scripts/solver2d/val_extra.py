import os
import numpy as np, sys
sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..','src'))
from cpw2d_fdtdgrid import run
from cpw2d import solve
from cpwgen.geometry import cpw_z0
def iou(a,b,f):
    m1=np.zeros(len(f),bool); m2=np.zeros(len(f),bool)
    for lo,hi in a: m1|=(f>=lo)&(f<=hi)
    for lo,hi in b: m2|=(f>=lo)&(f<=hi)
    return (m1&m2).sum()/(m1|m2).sum()
f7=np.round(np.arange(1.5,7.0001,0.01),3); f8=np.round(np.arange(1.5,8.0001,0.01),3)
M18=[[2.3,2.95],[3.4,5.86]]; C18=[[2.4,2.97],[3.4,6.27]]; H18=[[2.39,3.04],[3.4,6.24]]; O18=[[2.6,3.1],[3.48,6.2]]
M17=[[2.62,2.73],[3.02,7.3]]; C17=[[2.519,2.729],[3.093,6.684]]; A17=[[2.57,2.71],[3.14,6.33]]; B17=[[2.66,2.88],[3.22,6.68]]
print("2018: CST-meas %.2f HFSS-meas %.2f CST-HFSS %.2f openEMS-meas %.2f openEMS-CST %.2f openEMS-HFSS %.2f"%(iou(C18,M18,f7),iou(H18,M18,f7),iou(C18,H18,f7),iou(O18,M18,f7),iou(O18,C18,f7),iou(O18,H18,f7)))
print("2017: CST-meas %.2f  A-meas %.2f B-meas %.2f A-CST %.2f B-CST %.2f"%(iou(C17,M17,f8),iou(A17,M17,f8),iou(B17,M17,f8),iou(A17,C17,f8),iou(B17,C17,f8)))
print("2017 on 1.5-7 grid: CST-meas %.2f A-meas %.2f"%(iou(C17,M17,f7),iou(A17,M17,f7)))
# CPW of validation antennas
for nm,(w,g,h,er,fmax) in {"Manouare18":(2.8,0.4,1.6,4.2,7e9),"Manouare17":(2.8,0.4,1.56,4.3,8e9)}.items():
    lam=299792458.0/fmax*1e3/np.sqrt(er)
    zc=cpw_z0(w,g,h,er); Zfd,e,_=run(4,8,True,w=w,g=g,h=h,er=er,res=lam/40,W=10.0); Zc,ec,_=solve(w=w,g=g,h=h,er=er,xg=10,xsub=10,hmin=0.005)
    print(nm,"conformal %.1f/%.3f  2D-fine %.1f/%.3f  2D on verif mesh (thirds g4 s8) %.1f/%.3f"%(zc[0],zc[1],Zc,ec,Zfd,e))

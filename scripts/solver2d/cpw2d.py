import os
"""2D quasi-static FD (finite-volume) Laplace solver for zero-thickness CPW, even mode, half domain."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl, sys
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..','src'))
from cpwgen.geometry import cpw_z0
C0=299792458.0; E0=8.8541878128e-12
def grid(points, hmin, hmax, lo, hi, r=1.08):
    # nonuniform 1D grid refined near points
    xs=[lo]
    x=lo
    while x<hi:
        dist=min(abs(x-p) for p in points)
        h=min(hmax, hmin+ (r-1)*dist)
        x=x+h; xs.append(min(x,hi))
    xs=np.unique(np.concatenate([xs, points]))
    xs=np.array(sorted(xs)); keep=[xs[0]]
    for v in xs[1:]:
        if v-keep[-1]>hmin*0.3: keep.append(v)
    return np.array(keep)
def solve(w=3.0,g=0.30,h=1.6,er=4.4,xg=15.0,xsub=15.0,box=80.0,hmin=0.004,hmax=2.0):
    a,b=w/2,w/2+g
    x=grid([0,a,b,xg,xsub],hmin,hmax,0,box)
    z=grid([-h,0],hmin,hmax,-box,box)
    nx,nz=len(x),len(z)
    # cell permittivity (cells between nodes)
    xc=0.5*(x[1:]+x[:-1]); zc=0.5*(z[1:]+z[:-1])
    def C(epsr):
        eps=np.ones((nx-1,nz-1))
        sub=(xc[:,None]<xsub)&(zc[None,:]>-h)&(zc[None,:]<0)
        eps[sub]=epsr
        idx=lambda i,k:i*nz+k
        N=nx*nz
        dx=np.diff(x); dz=np.diff(z)
        rows=[];cols=[];vals=[]
        # face conductances: between node (i,k) and (i+1,k): eps avg over cells (i,k-1),(i,k) weighted by dz
        # Gx[i,k] for i in 0..nx-2, k in 0..nz-1
        Gx=np.zeros((nx-1,nz)); Gz=np.zeros((nx,nz-1))
        for k in range(nz):
            s=np.zeros(nx-1)
            if k>0: s+=eps[:,k-1]*dz[k-1]/2
            if k<nz-1: s+=eps[:,k]*dz[k]/2
            Gx[:,k]=s/dx
        for i in range(nx):
            s=np.zeros(nz-1)
            if i>0: s+=eps[i-1,:]*dx[i-1]/2
            if i<nx-1: s+=eps[i,:]*dx[i]/2
            Gz[i,:]=s/dz
        # fixed nodes
        fixed=np.zeros((nx,nz),bool); val=np.zeros((nx,nz))
        k0=np.argmin(abs(z-0))
        strip=x<=a+1e-12; gnd=(x>=b-1e-12)&(x<=xg+1e-12)
        fixed[strip,k0]=True; val[strip,k0]=1.0
        fixed[gnd,k0]=True
        fixed[-1,:]=True; fixed[:,0]=True; fixed[:,-1]=True   # outer box = 0 (x=0 Neumann)
        I=np.arange(N).reshape(nx,nz)
        diag=np.zeros((nx,nz))
        def add(i1,k1,i2,k2,G):
            pass
        # assemble via vectorized edges
        r_=[];c_=[];v_=[]
        # x-edges
        A=I[:-1,:].ravel(); B=I[1:,:].ravel(); G=Gx.ravel()
        r_ += [A,B,A,B]; c_ += [A,B,B,A]; v_ += [G,G,-G,-G]
        A=I[:,:-1].ravel(); B=I[:,1:].ravel(); G=Gz.ravel()
        r_ += [A,B,A,B]; c_ += [A,B,B,A]; v_ += [G,G,-G,-G]
        K=sp.csr_matrix((np.concatenate(v_),(np.concatenate(r_),np.concatenate(c_))),shape=(N,N))
        f=fixed.ravel(); u=~f
        phi=val.ravel().copy()
        rhs=-K[u][:,f]@phi[f]
        phi[u]=spl.spsolve(K[u][:,u].tocsc(),rhs)
        Wq=phi@(K@phi)   # = sum G (dphi)^2 = 2*energy/eps0 (per half)
        return 2*Wq*E0  # C per unit length, full line (two halves), V=1: C=2W/V^2; Wq=sum G dphi^2 = 2W/eps0 for half
    Cd=C(er); Ca=C(1.0)
    ee=Cd/Ca; Z=1/(C0*np.sqrt(Cd*Ca))
    return Z,ee,nx*nz
if __name__=="__main__":
    print("conformal", cpw_z0(3.0,0.30,1.6,4.4))
    from cpwgen.geometry import DesignSpace
    ds=DesignSpace(); print("ds.gap",ds.gap, cpw_z0(ds.w_feed,ds.gap,ds.h,ds.er))
    g=ds.gap
    for hmin in (0.01,0.005,0.0025):
        print("finite gnd/sub 15mm, hmin",hmin, solve(g=g,hmin=hmin))
    print("wide gnd/sub 60mm", solve(g=g,xg=60,xsub=60,box=150,hmin=0.005))
    print("gnd 15, sub 60", solve(g=g,xg=15,xsub=60,box=150,hmin=0.005))

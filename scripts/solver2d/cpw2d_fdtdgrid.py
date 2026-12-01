"""Same 2D FV Laplace solver but on FDTD-like meshes (fixed z cells in substrate, 1.4 grading)."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
C0=299792458.0; E0=8.8541878128e-12
def grade(start, step, stop, hmax, r=1.4):
    out=[]; x=start; h=step
    direction=np.sign(stop-start)
    while abs(stop-x)>1e-9:
        h=min(h*r,hmax); xn=x+direction*h
        if (stop-xn)*direction< h*0.5: xn=stop
        out.append(xn); x=xn
    return out
def fill(a,b,hmax):
    n=max(1,int(np.ceil((b-a)/hmax))); return list(np.linspace(a,b,n+1))
def capac(x,z,fixed_fn,eps_fn):
    nx,nz=len(x),len(z); xc=0.5*(x[1:]+x[:-1]); zc=0.5*(z[1:]+z[:-1])
    eps=eps_fn(xc[:,None],zc[None,:])*np.ones((nx-1,nz-1))
    dx=np.diff(x); dz=np.diff(z)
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
    N=nx*nz; I=np.arange(N).reshape(nx,nz)
    r_=[];c_=[];v_=[]
    for A,B,G in ((I[:-1,:].ravel(),I[1:,:].ravel(),Gx.ravel()),(I[:,:-1].ravel(),I[:,1:].ravel(),Gz.ravel())):
        r_ += [A,B,A,B]; c_ += [A,B,B,A]; v_ += [G,G,-G,-G]
    K=sp.csr_matrix((np.concatenate(v_),(np.concatenate(r_),np.concatenate(c_))),shape=(N,N))
    fixed,val=fixed_fn(x,z)
    f=fixed.ravel(); u=~f; phi=val.ravel().astype(float)
    phi[u]=spl.spsolve(K[u][:,u].tocsc(),-K[u][:,f]@phi[f])
    return 2*(phi@(K@phi))*E0
def run(gcells, subcells, thirds, w=3.0,g=0.29947662994140367,h=1.6,er=4.4,res=0.5117,res_air=2.86,W=15.0,margin=25.0, zfine=None):
    a,b=w/2,w/2+g; d=g/gcells
    if not thirds:
        slot=list(np.linspace(a,b,gcells+1)); lo_edge,hi_edge=a,b; dlo=dhi=d
    else:
        n_int=max(int(round(gcells-4/3)),1)
        inner=list(np.linspace(a+2*d/3,b-2*d/3,n_int+1)); slot=[a-d/3]+inner+[b+d/3]
    # strip side: from slot[0] down to 0 graded
    xs=sorted(set([0.0]+grade(slot[0],slot[1]-slot[0],0.0,res)+slot+grade(slot[-1],slot[-1]-slot[-2],W,res)))
    xs=xs+grade(W,xs[-1]-xs[-2],W+margin,res_air)
    xs=np.array(sorted(set(np.round(xs,6))))
    # z: substrate -h..0 with subcells, metal at 0
    zs=list(np.linspace(-h,0,subcells+1))
    dzs=h/subcells
    if zfine:  # extra refinement near metal plane
        zs=sorted(set(zs+list(np.linspace(-zfine[0],0,zfine[1]+1))+list(np.linspace(0,zfine[0],zfine[1]+1))))
        top=grade(zfine[0],zfine[0]/zfine[1],res,res)  # not used
    up=grade(max(zs),zs[-1]-zs[-2],h+margin,res_air)
    dn=grade(-h,zs[1]-zs[0],-h-margin,res_air)
    zs=np.array(sorted(set(np.round(zs+up+dn,6))))
    def fixed_fn(x,z):
        fx=np.zeros((len(x),len(z)),bool); v=np.zeros_like(fx,float)
        k0=np.argmin(abs(z)); 
        strip=x<=a+1e-9; gnd=(x>=b-1e-9)&(x<=W+1e-9)
        fx[strip,k0]=True; v[strip,k0]=1; fx[gnd,k0]=True
        fx[-1,:]=True; fx[:,0]=True; fx[:,-1]=True
        return fx,v
    Cd=capac(xs,zs,fixed_fn,lambda X,Z: np.where((X<W)&(Z>-h)&(Z<0),er,1.0))
    Ca=capac(xs,zs,fixed_fn,lambda X,Z: np.ones(np.broadcast(X,Z).shape))
    return 1/(C0*np.sqrt(Cd*Ca)), Cd/Ca, len(xs)*len(zs)
if __name__=="__main__":
    for th in (False,True):
        for gc in (3,4,6,8,12):
            Z,e,n=run(gc,8,th); print("thirds" if th else "edges", gc, "sub8  Z0 %.2f eps %.3f"%(Z,e))
    for th in (False,True):
        for sc in (8,16,32,64):
            Z,e,n=run(12,sc,th); print("thirds" if th else "edges", 12, "sub%d Z0 %.2f eps %.3f"%(sc,Z,e))

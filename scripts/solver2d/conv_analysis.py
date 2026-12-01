import os
import numpy as np, sys
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
from mesh_convergence import compare, _bands
z=np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..','results','convergence/curves.npz')
f=z['f_ghz']; keys=[k for k in z.files if k not in('f_ghz','design_idx') and not k.startswith('runtime/')]
print(keys, z[keys[0]].shape, f[0], f[-1], len(f))
A=z['l/80 g6 s12 edges (ref)']; B=z['l/80 g6 s12 thirds (ref)']
DT=z['l/30 g3 s6 thirds']; VT=z['l/40 g4 s8 thirds']; DE=z['l/30 g3 s6 (dataset)']; VE=z['l/40 g4 s8 (verification)']
n=A.shape[0]
def per_design(ref,x):
    return [compare(f,ref[i],x[i]) for i in range(n)]
def summ(cmp, idx=None):
    idx=range(n) if idx is None else idx
    sh=np.concatenate([cmp[i]['res_shift_mhz'] for i in idx])
    return dict(mae=np.mean([cmp[i]['mae30_db'] for i in idx]), med=np.nanmedian(np.abs(sh)), p90=np.nanpercentile(np.abs(sh),90),
                mean_signed=np.nanmean(sh), nb=len(sh), iou=np.nanmean([cmp[i]['iou'] for i in idx]))
print("\n== signed mean shifts vs A / vs B ==")
for k in keys:
    a=summ(per_design(A,z[k])); b=summ(per_design(B,z[k]))
    print("%-28s vsA mae %.2f med %.0f p90 %.0f mean %+.0f nb %d | vsB mae %.2f med %.0f p90 %.0f mean %+.0f"%(k,a['mae'],a['med'],a['p90'],a['mean_signed'],a['nb'],b['mae'],b['med'],b['p90'],b['mean_signed']))
print("\n== dataset -> verification ==")
for name,(r,x) in {"thirds DT->VT (ref=VT)":(VT,DT),"edges DE->VE (ref=VE)":(VE,DE),"cross DT->VE":(VE,DT)}.items():
    s=summ(per_design(r,x)); print(name, {k:round(float(v),3) for k,v in s.items()})
# bootstrap CIs over designs
rng=np.random.default_rng(0)
def boot(r,x,B_=10000):
    cmp=per_design(r,x); out=[]
    for _ in range(B_):
        idx=rng.integers(0,n,n); s=summ(cmp,idx); out.append([s['mae'],s['med'],s['p90'],s['mean_signed']])
    out=np.array(out); s=summ(cmp)
    return s, np.nanpercentile(out,[2.5,97.5],axis=0)
print("\n== bootstrap 95% CI (resample designs) [mae, med, p90, mean_signed] ==")
for name,(r,x) in {"A vs B":(A,B),"DT->VT":(VT,DT),"DE->VE":(VE,DE),"VT vs A":(A,VT),"VT vs B":(B,VT),"DT vs A":(A,DT),"DT vs B":(B,DT),"DE vs A":(A,DE)}.items():
    s,ci=boot(r,x)
    print("%-8s mae %.2f [%.2f,%.2f]  med %.0f [%.0f,%.0f]  p90 %.0f [%.0f,%.0f]  mean %+.0f [%+.0f,%+.0f]"%(name,s['mae'],ci[0,0],ci[1,0],s['med'],ci[0,1],ci[1,1],s['p90'],ci[0,2],ci[1,2],s['mean_signed'],ci[0,3],ci[1,3]))
# paired bootstrap: thirds vs edges dataset->verif MAE difference
cT=per_design(VT,DT); cE=per_design(VE,DE)
mT=np.array([c['mae30_db'] for c in cT]); mE=np.array([c['mae30_db'] for c in cE])
d=[]; 
for _ in range(10000):
    idx=rng.integers(0,n,n); d.append(mE[idx].mean()-mT[idx].mean())
print("paired MAE diff edges-thirds %.3f CI [%.3f, %.3f]; per-design thirds<edges in %d/12"%(mE.mean()-mT.mean(),*np.percentile(d,[2.5,97.5]),(mT<mE).sum()))
print("per-design MAE DT->VT", np.round(mT,2)); print("per-design MAE DE->VE", np.round(mE,2))
mAB=np.array([c['mae30_db'] for c in per_design(A,B)]); print("per-design MAE A-B", np.round(mAB,2))
# between A and B
print("\n== does config lie between A and B (per A-band, centre within [min,max]+-10MHz) ==")
for k in keys:
    x=z[k]; tot=0; btw=0
    for i in range(n):
        for lo,hi in _bands(f,A[i]):
            c=0.5*(lo+hi)
            def near(cur):
                bb=_bands(f,cur)
                if not bb: return np.nan
                return 0.5*sum(min(bb,key=lambda b:abs(0.5*(b[0]+b[1])-c)))
            cb,cx=near(B[i]),near(x[i])
            if np.isnan(cb) or np.isnan(cx): continue
            tot+=1; btw+= (min(c,cb)-0.0101)<=cx<=(max(c,cb)+0.0101)
    print("%-28s %d/%d"%(k,btw,tot))
# per-point decision flips
print("\n== -10 dB decision disagreement per frequency point (all pts / pts where either < -7 dB) ==")
pairs={"A-B":(A,B),"VT-A":(VT,A),"VT-B":(VT,B),"DT-VT":(DT,VT),"DE-VE":(DE,VE),"DT-A":(DT,A),"DT-B":(DT,B),"VE-A":(VE,A)}
for nm,(x,y) in pairs.items():
    dx=x<-10; dy=y<-10; rel=(x<-7)|(y<-7)
    print("%-6s all %.3f  relevant %.3f  (n_rel %d)"%(nm,(dx!=dy).mean(),(dx!=dy)[rel].mean(),rel.sum()))
# synthetic specs at dataset-thirds resonances
print("\n== synthetic band specs centred at DT resonances ==")
def specs():
    S=[]
    for i in range(n):
        for lo,hi in _bands(f,DT[i]):
            m=(f>=lo)&(f<=hi); fr=f[m][np.argmin(DT[i][m])]; bw=hi-lo
            for frac in (0.5,0.8,1.0):
                w=frac*bw; S.append((i,fr-w/2 if frac<1 else lo,fr+w/2 if frac<1 else hi,'frac%.1f'%frac,False))
                S.append((i,fr-w/2 if frac<1 else lo,fr+w/2 if frac<1 else hi,'frac%.1f+guard'%frac,True))
            for w in (0.1,0.2,0.4):
                S.append((i,fr-w/2,fr+w/2,'abs%dMHz'%(w*1e3),False))
    return S
def ok(curve,lo,hi,guard,tol=0.0):
    m=(f>=lo-1e-9)&(f<=hi+1e-9)
    good=(curve[m]<-10+tol).all()
    if guard:
        g=((f>=lo-0.3)&(f<=lo-0.1))|((f>=hi+0.1)&(f<=hi+0.3))
        good&= (curve[g]>-10-tol).all()
    return good
S=specs(); print("n specs",len(S), "designs", n)
for tol in (0.0,0.5):
    res={k:np.array([ok(c[i],lo,hi,g,tol) for (i,lo,hi,_,g) in S]) for k,c in {"DT":DT,"VT":VT,"A":A,"B":B,"DE":DE,"VE":VE}.items()}
    print(" tol %.1f dB: pass rates"%tol, {k:round(v.mean(),3) for k,v in res.items()})
    def cond(a,b): m=res[b]; return res[a][m].mean(), m.sum()
    print("   P(VT|DT)=%.3f (n=%d)  P(VE|DE)=%.3f  P(A|VT)=%.3f  P(B|VT)=%.3f  P(A&B|VT)=%.3f"%(cond('VT','DT')[0],cond('VT','DT')[1],cond('VE','DE')[0],cond('A','VT')[0],cond('B','VT')[0],(res['A']&res['B'])[res['VT']].mean()))
    print("   agreement A==B %.3f  VT==A %.3f  VT==B %.3f  DT==VT %.3f DE==VE %.3f"%((res['A']==res['B']).mean(),(res['VT']==res['A']).mean(),(res['VT']==res['B']).mean(),(res['DT']==res['VT']).mean(),(res['DE']==res['VE']).mean()))
    # by type
    types=sorted(set(s[3] for s in S))
    for t in types:
        m=np.array([s[3]==t for s in S])
        print("    %-15s n=%3d  P(VT|DT)=%.2f  P(A|VT)=%.2f  P(B|VT)=%.2f  A==B %.2f"%(t,m.sum(),res['VT'][m&res['DT']].mean() if (m&res['DT']).any() else np.nan,res['A'][m&res['VT']].mean() if (m&res['VT']).any() else np.nan,res['B'][m&res['VT']].mean() if (m&res['VT']).any() else np.nan,(res['A']==res['B'])[m].mean()))
    # bootstrap CI over designs of P(VT|DT) and A==B
    ids=np.array([s[0] for s in S]); bs1=[];bs2=[];bs3=[]
    for _ in range(5000):
        dsel=rng.integers(0,n,n); w=np.bincount(dsel,minlength=n)[ids].astype(float)
        m=res['DT']; bs1.append((w*res['VT']*m).sum()/max((w*m).sum(),1)); bs2.append((w*(res['A']==res['B'])).sum()/w.sum())
        m2=res['VT']; bs3.append((w*(res['A']&res['B'])*m2).sum()/max((w*m2).sum(),1))
    print("   CI P(VT|DT) [%.2f,%.2f]  CI A==B [%.2f,%.2f]  CI P(A&B|VT) [%.2f,%.2f]"%(*np.percentile(bs1,[2.5,97.5]),*np.percentile(bs2,[2.5,97.5]),*np.percentile(bs3,[2.5,97.5])))
# margin: max pointwise
M50=z['l/30 g3 s6 margin50']; M75=z['l/30 g3 s6 margin75']
for nm,M in (("m50",M50),("m75",M75)):
    dd=np.abs(np.clip(M,-30,0)-np.clip(DE,-30,0)); print(nm,"vs margin25: mean MAE %.3f  max per-design MAE %.3f  max pointwise %.2f dB"%(dd.mean(1).mean(),dd.mean(1).max(),dd.max()))
# number of bands, resonance spread, diversity
nb=[len(_bands(f,A[i])) for i in range(n)]; print("bands per design (A):",nb)
print("resonance freqs (A, deepest):",[round(float(f[np.argmin(A[i])]),2) for i in range(n)])
print("min S11 A:",np.round(A.min(1),1))
print("\n== match-only specs (no guards) ==")
S2=[s for s in S if not s[4]]; ids=np.array([s[0] for s in S2])
for tol in (0.0,0.5):
    res={k:np.array([ok(c[i],lo,hi,False,tol) for (i,lo,hi,_,g) in S2]) for k,c in {"DT":DT,"VT":VT,"A":A,"B":B}.items()}
    def cb(fn):
        out=[]
        for _ in range(5000):
            w=np.bincount(rng.integers(0,n,n),minlength=n)[ids].astype(float); out.append(fn(w))
        return np.percentile(out,[2.5,97.5])
    p1=lambda w: (w*res['VT']*res['DT']).sum()/max((w*res['DT']).sum(),1)
    p2=lambda w: (w*(res['A']==res['B'])).sum()/w.sum()
    p3=lambda w: (w*(res['A']&res['B'])*res['VT']).sum()/max((w*res['VT']).sum(),1)
    p4=lambda w: (w*(res['A']|res['B'])*res['VT']).sum()/max((w*res['VT']).sum(),1)
    one=np.ones(len(S2))
    print(" tol %.1f n=%d: P(VT|DT) %.2f %s | A==B %.2f %s | P(A&B|VT) %.2f %s | P(A|B|VT) %.2f %s"%(tol,len(S2),p1(one),np.round(cb(p1),2),p2(one),np.round(cb(p2),2),p3(one),np.round(cb(p3),2),p4(one),np.round(cb(p4),2)))
cA=per_design(A,DT); cA2=per_design(A,DE)
a1=np.array([c['mae30_db'] for c in cA]); a2=np.array([c['mae30_db'] for c in cA2])
d=[(a2[idx].mean()-a1[idx].mean()) for idx in (rng.integers(0,n,n) for _ in range(10000))]
print("DE-vs-A minus DT-vs-A MAE: %.3f CI %s; designs DT closer to A: %d/12"%(a2.mean()-a1.mean(),np.round(np.percentile(d,[2.5,97.5]),3),(a1<a2).sum()))
cV=per_design(A,VT); cV2=per_design(A,VE)
v1=np.array([c['mae30_db'] for c in cV]); v2=np.array([c['mae30_db'] for c in cV2])
d=[(v2[idx].mean()-v1[idx].mean()) for idx in (rng.integers(0,n,n) for _ in range(10000))]
print("VE-vs-A minus VT-vs-A MAE: %.3f CI %s; designs VT closer to A: %d/12"%(v2.mean()-v1.mean(),np.round(np.percentile(d,[2.5,97.5]),3),(v1<v2).sum()))

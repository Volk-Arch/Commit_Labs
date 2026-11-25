import numpy as np, sys, glob
sys.path.insert(0,'/home/claude/goldlab')
from goldlab import observe as Ob, hinv as Hv
tag=sys.argv[1]; E0=float(sys.argv[2]); H=float(sys.argv[3])
ed=np.arange(2.0,H-1.0+1e-9,0.25); tc=0.5*(ed[1:]+ed[:-1])
def binned(tt,vv):
    kb=np.digitize(tt,ed)-1; ok=(kb>=0)&(kb<len(ed)-1); cnt=np.bincount(kb[ok],minlength=len(ed)-1)
    return (np.bincount(kb[ok],vv[ok].real,len(ed)-1)+1j*np.bincount(kb[ok],vv[ok].imag,len(ed)-1))/np.maximum(cnt,1)
res={}
for fn in sorted(glob.glob('he_lin_%s_lam*.npy'%tag)):
    lam=float(fn.split('lam')[1][:-4]); a=np.load(fn); s=binned(a[:,0],a[:,1]+1j*a[:,2])
    # спектр по всей оси, чтобы видеть состав
    om=np.linspace(-3,3,1201); S=Ob.spectrum(tc,s,om); pk=sorted(Ob.peaks(om,S/S.max(),0.03),key=lambda z:-z[1])[:6]
    # МНК: набор частот {ω, E0, 0, −E0, −ω} c затуханием 0; скан ω
    best=None
    for w in np.linspace(1.5,2.2,1401):
        fr=[w,E0,0.0,-E0,-w]; A=np.exp(-1j*np.outer(tc,fr)); A=np.c_[A,tc]
        c,res_,*_=np.linalg.lstsq(A,s,rcond=None); rr=np.linalg.norm(A@c-s)
        if best is None or rr<best[0]: best=(rr,w,np.abs(c))
    # hinv по сигналу с прореживанием 0.5
    om_,ga_,w_=Hv.pencil(s[None,::2],0.5,6)
    res[lam]=best[1]
    print('λ=%.2f: спектр пики %s | МНК ω_пары = %.4f (ампл %s) | hinv(dt .5): %s'%(lam,[(round(x,3),round(y,2)) for x,y in pk],best[1],' '.join('%.2g'%v for v in best[2]),' '.join('(%.3f,%.3f,%.2f)'%(a_,b_,c_/w_[0]) for a_,b_,c_ in zip(om_,ga_,w_))))
if 0.0 in res:
    print('сдвиги МНК:',{k:round(v-res[0.0],4) for k,v in res.items()})

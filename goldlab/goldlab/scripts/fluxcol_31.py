"""К7л: что расщепляет поток J внутри поколения — цвета ли? (журнал `track31-doc` §141). Для каждой нуль-точки около тройки — вид (плоскость ряби), «цвет» по спинорным весам
(после снятия орбитального знака своей плоскости: все веса одного знака — лептон, иначе цвет = плоскость-изгой) и наклон dλ/dM = −⟨Γ₇⟩. Поток (0.5, 0.5, ±0.5)."""
import os, sys, numpy as np, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
os.environ['B']='0,0,0'
src=open(_D+'/flux6_31.py').read().split('# нуль-точки по секторам')[0].replace('os.path.dirname(os.path.abspath(__file__))', repr(_D))
exec(src)
def tag(kk):
    s=[j for j in range(3) if kk[j] in (3,5)]
    if len(s)!=1: return None
    j=s[0]; wts=[]
    for q in range(3):
        k=kk[q]; 
        if q==j: k=(k-4)%8
        wts.append(+1 if k==1 else -1)
    # цвет: лептон, если все веса одного знака; иначе «плоскость-изгой»
    if len(set(wts))==1: col='L'
    else:
        odd=[q for q in range(3) if wts.count(wts[q])==1][0]; col='c%d'%odd
    return j, col, tuple(wts)
for cfg in os.environ.get('CFG','0.5,0.5,0.5;0.5,0.5,-0.5').split(';'):
    Bv=[float(x) for x in cfg.split(',')]; H0b,_,_=dirac_flux(c,I,w,1.0,Bv); cr=[]
    for kk,B_ in Bs.items():
        t=tag(kk)
        if t is None: continue
        h0=(B_.conj().T@(H0b@B_)).toarray(); g7=blk[kk][1]; vp=blk[kk][2]; A=g7@(h0-eb*vp)
        ev,V=la.eig(A)
        for q,e in enumerate(ev):
            if abs(e.imag)<1e-7*abs(e.real) and 11.3<e.real<12.0:
                v=V[:,q]; Hm=h0-e.real*g7-eb*vp; _,s_,Vh=la.svd(Hm); nv=Vh[-1].conj()
                slope=-np.real(nv.conj()@g7@nv)
                cr.append((e.real,t[0],t[1],t[2],slope))
    cr.sort(); print('B =',Bv)
    out=[]
    for m_,j,col,wts,sl in cr:
        rel='совп' if col=='c%d'%j else ('лепт' if col=='L' else 'чуж')
        out.append('%.4f в%d %s %s %+.2f'%(m_,j,col,rel,sl))
    print('\n'.join(out[:40]),flush=True)
    if Bv[2] > 0:
        Mq = {}
        for m_, j, col, wts, sl in cr:
            if j == 0 and col != 'L': Mq.setdefault(col, set()).add(round(m_, 4))
        first = {col: min(v) for col, v in Mq.items()}
        print('К7л-итог. B = %s: у вида 0 первая нуль-точка цвета c0 (совпадает с плоскостью вида) %.4f, цветов c1, c2 — %.4f и %.4f: цвета расщеплены по отношению к поколению: %s' % (Bv, first.get('c0', 0), first.get('c1', 0), first.get('c2', 0), 'да' if len(set(first.values())) > 1 else 'нет'), flush=True)

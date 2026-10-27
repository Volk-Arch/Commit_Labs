"""К7к-6б: массы трёх видов тройки (и «одиночки/двойки») при потоке J в целых квантах через тонкие плоскости (квант ≈ 0.6: площадь окна плоскости (2τ)²), при массе стенки
мира без потока M = 11.719532 (журнал `track31-doc` §140). Точно, по секторам; печать — по 8 низших |λ| на вид."""
import os, sys, numpy as np, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
os.environ['B']='0,0,0'
src=open(os.path.join(_D, 'flux6_31.py'), encoding='utf-8').read().split('# нуль-точки по секторам')[0].replace('os.path.dirname(os.path.abspath(__file__))', repr(_D))
exec(src)
Mw=float(os.environ.get('MW','11.719532'))
for cfg in os.environ.get('CFG','0,0,0;0.6,0,0;0.6,0.6,0;1.2,0.6,0;1.8,1.2,0.6').split(';'):
    Bv=[float(x) for x in cfg.split(',')]; H0b,_,_=dirac_flux(c,I,w,1.0,Bv); low={0:[],1:[],2:[],'о':[]}
    for kk,B_ in Bs.items():
        s=[j for j in range(3) if kk[j] in (3,5)]
        if len(s)>1: continue
        h0=(B_.conj().T@(H0b@B_)).toarray(); g7=blk[kk][1]; vp=blk[kk][2]
        e=np.abs(la.eigvalsh(h0-Mw*g7-eb*vp)); low[s[0] if s else 'о']+=list(np.sort(e)[:2])
    print('B=%s, M=%.4f: '%(Bv,Mw)+'; '.join('%s: %s'%('вид%d'%k if k!='о' else 'од/дв', ' '.join('%.2e'%x for x in sorted(v)[:8])) for k,v in low.items()), flush=True)
print('К7к-6б-итог. готово')

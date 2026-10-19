"""Углы внутри цепочки читаются из порядка: у цепочки y ≺ x ≺ z все вершины сравнимы, и три счёта интервалов задают «излом»
(лоренцев треугольник: ch η = (τ²_yz − τ²_yx − τ²_xz)/(2 τ_yx τ_xz), η — быстрота между шагами). Четыре вершины — ещё и «закрутку».
Сверка с координатами на кристалле; шаги разной длины (n — событий в интервале шага)."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import sys, math, numpy as np
sys.path.insert(0,_ROOT)
from goldlab import worlds as Wd, ordercone as Oc
H=17.0; X=Wd.gold31(1.0,'diamond',H=H).X; X=X[np.argsort(X[:,0])]; U,C,Cnt=Oc.causal(X); tab=np.load(_os.path.join(_ROOT, 'goldlab', 'data', 'nv_table_gold31.npy'))
tau2=lambda n: np.sqrt(24*tab[np.minimum(n.astype(int),len(tab)-1)]/math.pi)     # τ² из счёта
rng=np.random.default_rng(1); N=len(X)
def eta_true(y,x,z):
    a=X[x]-X[y]; b=X[z]-X[x]; ta=math.sqrt(a[0]**2-(a[1:]**2).sum()); tb=math.sqrt(b[0]**2-(b[1:]**2).sum())
    return math.acosh(max(1.0,(a[0]*b[0]-(a[1:]*b[1:]).sum())/(ta*tb)))
for lo,hi in ((5,15),(20,60),(80,250)):
    errs=[]; tr=[]
    for _ in range(4000):
        x=rng.integers(N); ys=np.nonzero(C[:,x]&(Cnt[:,x]>=lo)&(Cnt[:,x]<=hi))[0]; zs=np.nonzero(C[x,:]&(Cnt[x,:]>=lo)&(Cnt[x,:]<=hi))[0]
        if len(ys)==0 or len(zs)==0: continue
        y=rng.choice(ys); z=rng.choice(zs)
        A=tau2(np.array([Cnt[y,x]]))[0]; B=tau2(np.array([Cnt[x,z]]))[0]; Cc=tau2(np.array([Cnt[y,z]]))[0]
        ch=(Cc-A-B)/(2*math.sqrt(A*B)); e_o=math.acosh(max(1.0,ch)); e_t=eta_true(y,x,z); errs.append(e_o-e_t); tr.append(e_t)
        if len(errs)>=600: break
    errs=np.array(errs); tr=np.array(tr)
    print('шаги с n ∈ [%d, %d]: излом η (быстрота) истинный %.2f ± %.2f; из счёта — ошибка %.3f ± %.3f (корреляция %.3f)'%(lo,hi,tr.mean(),tr.std(),errs.mean(),errs.std(),np.corrcoef(tr,tr+errs)[0,1]))

# Поворот Вигнера (прецессия Томаса): у цепочки y0 ≺ y1 ≺ y2 ≺ y3 три шага u1, u2, u3; все попарные произведения u_i·u_j — из счётов интервалов
# между вершинами (все сравнимы): u1·u3 = ½[τ²(y0,y3) + τ²(y1,y2) − τ²(y0,y2) − τ²(y1,y3)]. Треугольник скоростей на гиперболоиде:
# стороны — быстроты η12, η23, η13; поворот спина при обходе = площадь треугольника = π − (сумма углов) (Гаусс–Бонне).
def tri_area(e12,e23,e13):
    # углы гиперболического треугольника по сторонам (гиперболическая теорема косинусов)
    def ang(a,b,c):  # угол против стороны c
        v=(math.cosh(a)*math.cosh(b)-math.cosh(c))/(math.sinh(a)*math.sinh(b)); return math.acos(max(-1,min(1,v)))
    A=ang(e12,e13,e23); B=ang(e12,e23,e13); Cg=ang(e23,e13,e12); return math.pi-(A+B+Cg)
def dot_from(t2):  # t2[i][j] = τ²(y_i, y_j) для i<j
    g=lambda i,j: t2[min(i,j)][max(i,j)]
    tau=[math.sqrt(g(k,k+1)) for k in range(3)]
    d12=0.5*(g(0,2)-g(0,1)-g(1,2)); d23=0.5*(g(1,3)-g(1,2)-g(2,3)); d13=0.5*(g(0,3)+g(1,2)-g(0,2)-g(1,3))
    e=lambda d,a,b: math.acosh(max(1.0,d/(a*b)))
    return e(d12,tau[0],tau[1]), e(d23,tau[1],tau[2]), e(d13,tau[0],tau[2])
res=[]
for _ in range(20000):
    y0=rng.integers(N); c1=np.nonzero(C[y0,:]&(Cnt[y0,:]>=20)&(Cnt[y0,:]<=80))[0]
    if len(c1)==0: continue
    y1=rng.choice(c1); c2=np.nonzero(C[y1,:]&(Cnt[y1,:]>=20)&(Cnt[y1,:]<=80))[0]
    if len(c2)==0: continue
    y2=rng.choice(c2); c3=np.nonzero(C[y2,:]&(Cnt[y2,:]>=20)&(Cnt[y2,:]<=80))[0]
    if len(c3)==0: continue
    y3=rng.choice(c3); ys=[y0,y1,y2,y3]
    t2o=[[0]*4 for _ in range(4)]; t2t=[[0]*4 for _ in range(4)]
    for i in range(4):
        for j in range(i+1,4):
            t2o[i][j]=float(tau2(np.array([Cnt[ys[i],ys[j]]]))[0]); d=X[ys[j]]-X[ys[i]]; t2t[i][j]=d[0]**2-(d[1:]**2).sum()
    try:
        ao=tri_area(*dot_from(t2o)); at=tri_area(*dot_from(t2t))
    except (ValueError, ZeroDivisionError): continue
    res.append((at,ao))
    if len(res)>=500: break
R_=np.array(res); print('поворот Вигнера (площадь треугольника скоростей) у 4-цепочек с шагами n∈[20,80]: истинный %.3f ± %.3f рад; из счёта: ошибка %.3f ± %.3f, корреляция %.3f'%(R_[:,0].mean(),R_[:,0].std(),(R_[:,1]-R_[:,0]).mean(),(R_[:,1]-R_[:,0]).std(),np.corrcoef(R_[:,0],R_[:,1])[0,1]))

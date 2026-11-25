"""Алгебра порядка, замер 2: функция Мёбиуса μ = ζ⁻¹ (обратный элемент «всё, что позже»). В непрерывном пределе □^{-d/2} ∝ ζ, значит
□^{d/2} ∝ μ: в 1+1 сам оператор Даламбера — это μ (и он должен быть ЛОКАЛЕН: жить только на малых интервалах), в 3+1 μ ∝ □² — квадрат.
Смотрим, на каких парах μ ≠ 0 и какой оно величины, как функция n = |I(y,x)|."""
import sys, math, numpy as np
sys.path.insert(0,'/home/claude/goldlab')
from goldlab import worlds as Wd
from scipy.linalg import solve_triangular
def mobius(Xt):
    o=np.argsort(Xt[:,0],kind='stable'); X=Xt[o]; dt=X[None,:,0]-X[:,None,0]; U=dt*dt-((X[None,:,1:]-X[:,None,1:])**2).sum(2)
    C=((dt>0)&(U>1e-12)); Z=np.eye(len(X))+C            # ζ (с диагональю), верхнетреугольная в порядке времени
    Mu=solve_triangular(Z,np.eye(len(X)),lower=False,unit_diagonal=True); Cf=C.astype(np.float64); N=Cf@Cf
    return C,N,Mu
w=Wd.gold11(1.0,9.0); X=np.c_[w.t,w.x]; X=X[np.abs(X[:,1])<6]
C,N,Mu=mobius(X); I,J=np.nonzero(C); n=N[I,J]; mu=Mu[I,J]
print('1+1 кристалл: событий %d, сравнимых пар %d'%(len(X),len(I)))
for k in range(0,6): m=n==k; print('  n=%d: пар %6d, μ: значения %s'%(k,m.sum(),dict(zip(*np.unique(np.round(mu[m]),return_counts=True))) if m.sum() else '-'))
m=n>=6; print('  n≥6: пар %d, доля μ≠0: %.4f, max|μ| %.0f'%(m.sum(),(np.abs(mu[m])>0.5).mean(),np.abs(mu[m]).max()))
X4=Wd.gold31(1.0,'cylinder',H=7.0,Rc=3.5,Rs=2.0).X
C,N,Mu=mobius(X4); I,J=np.nonzero(C); n=N[I,J]; mu=Mu[I,J]
print('3+1 кристалл: событий %d, сравнимых пар %d'%(len(X4),len(I)))
for lo,hi in ((0,1),(1,2),(2,3),(3,6),(6,20),(20,100),(100,1e9)):
    m=(n>=lo)&(n<hi)
    if m.sum(): print('  n∈[%g,%g): пар %7d, доля μ≠0 %.3f, |μ| медиана %.3g, max %.3g'%(lo,hi,m.sum(),(np.abs(mu[m])>0.5).mean(),np.median(np.abs(mu[m])),np.abs(mu[m]).max()))

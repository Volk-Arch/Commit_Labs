"""Развилка 3+1 (algebra-doc §7), проверка 1: поле без энергии E — фазой на коротких шагах.
Канон G (связи c + Бессель на сравнимых парах) раскладывается точно: G = (I − bK)⁻¹K, K = G(I + bG)⁻¹, b = −m²/ρ — короткие шаги K и остановки массы.
Поле входит только фазой e^{−i·Ū·ΔT} на каждом шаге K (Ū — среднее U на концах шага, ΔT — по часам ядра; ядро покоится); остановки — только масса.
Энергию никто не задаёт: уровень — частота моды. Сравнение: канон со вставкой при E (неподвижная точка), эйконал (фаза на шагах канона без остановок),
непрерывная теория тем же прибором. Малый мир (плотные матрицы), M = 1, α = 0.6 — атом компактный (радиус ~1.7)."""
import sys, math, time, numpy as np
sys.path.insert(0,'/home/claude/goldlab')
from goldlab import worlds as Wd, propagate as Pr, atom31f as Af
from scipy.special import j1
from scipy.linalg import solve_triangular
rho=1.0; M=float(sys.argv[1]) if len(sys.argv)>1 else 1.0; Af.AL=0.6; Af.A=0.5; H=14.0; R=5.5; T0=time.time(); c=math.sqrt(rho)/(2*math.pi*math.sqrt(6)); b=-M*M/rho
X=Wd.gold31(rho,'cylinder',H=H,Rc=R,Rs=50.0).X; X=np.ascontiguousarray(X[np.argsort(X[:,0],kind='stable')]); n=len(X)
dt=X[:,None,0]-X[None,:,0]; U2=dt*dt-((X[:,None,1:]-X[None,:,1:])**2).sum(2); C=(dt>0)&(U2>1e-12); del dt
Nn=C.astype(np.float32)@C.astype(np.float32); L=(C&(Nn==0)); del Nn
tau=np.sqrt(np.maximum(U2,0)); del U2
G=np.where(C,-M*j1(M*tau)/(4*np.pi*np.maximum(tau,1e-12)),0.0); del tau; G[L]+=c
print('M=%g: N=%d, сравнимых пар %d, связей %d   %.0f с'%(M,n,int(C.sum()),int(L.sum()),time.time()-T0),flush=True)
at=Af.Atom(X,rho,M,H,R); r=np.linalg.norm(X[:,1:],axis=1); t=X[:,0]; Uf=-Af.AL/np.sqrt(r*r+Af.A**2)
f=at.src()[:,0]; lev=lambda phi: Af.level_hinv(at,phi) if np.all(np.isfinite(phi)) else np.nan
def sweep(Gm,B):                                       # φ = G(f + Bφ), плотно
    src=f.astype(complex).copy(); phi=np.zeros(n,complex)
    for x in range(n):
        phi[x]=Gm[x,:x]@src[:x]; src[x]+=B[x]*phi[x]
    return phi
from goldlab import hinv as Hv
def modes(phi,tag):
    Y,dtb=Af.shell_channels(at,phi); om,ga,w=Hv.pencil(Y,dtb,8)
    print('   моды %s: '%tag+'  '.join('ω=%+.4f γ=%+.3f a=%.2g'%(o,g,a) for o,g,a in zip(om,ga,w)),flush=True)
E_c=Af.cont_level_hinv(M,R,H); print('непрерывная теория, тот же прибор: 1s %.4f'%E_c,flush=True)
E_A=Af._fixed_point(lambda E: lev(sweep(G,-(2*E*Uf-Uf*Uf)/rho)),0.85*M,tol=1e-4,it=8); print('A. канон, вставка при E (неподвижная точка): %.4f   %.0f с'%(E_A,time.time()-T0),flush=True)
PH=np.exp(-0.5j*(Uf[:,None]+Uf[None,:])*(t[:,None]-t[None,:]))          # фаза шага y → x по часам ядра
phiD=sweep(G*PH,np.zeros(n)); modes(phiD,'эйконал'); E_D=lev(phiD); print('D. эйконал: фаза на шагах канона, без остановок: %.4f'%E_D,flush=True)
K=solve_triangular((np.eye(n)+b*G).T,G.T,lower=False,unit_diagonal=True).T
print('K = G(I+bG)⁻¹ готово   %.0f с'%(time.time()-T0),flush=True)
chk=sweep(K,np.full(n,b)); ref=G@f; print('  сверка без поля: |K+остановки − канон|/|канон| = %.2e'%(np.linalg.norm(chk-ref)/np.linalg.norm(ref)),flush=True)
phiB=sweep(K*PH,np.full(n,b)); modes(phiB,'без E'); modes(sweep(G,-(2*E_A*Uf-Uf*Uf)/rho),'канон+E'); modes(ref,'свободно'); E_B=lev(phiB); print('B. короткие шаги K с фазой поля + остановки массы, БЕЗ E: %.4f   %.0f с'%(E_B,time.time()-T0),flush=True)
# B′: фаза только на связях и коротких шагах (n ≤ 30), глубокие шаги — без фазы (проверка: где действует поле)
print('итог: непрерывная %.4f | канон+E %.4f | без E (фаза на шагах K) %.4f | эйконал %.4f'%(E_c,E_A,E_B,E_D),flush=True)

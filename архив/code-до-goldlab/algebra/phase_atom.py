"""Развилка 3+1, проверка 2: настоящий атом канона (m = 1/τ², α = 0.6, R = 7.5, H = 20, ρ = 1) БЕЗ энергии E: поле ядра (счёт по связям, ядро
существует за 8 единиц до пинка) — фазой на каждом шаге канона по часам ядра. Сравнение: канон + вставка E, непрерывная теория тем же прибором."""
import sys, time, numpy as np
sys.path.insert(0,'/home/claude/goldlab')
from goldlab import atom31f as Af, rules31 as Ru
Af.AL=0.6; Af.A=0.5; M=1/((1+5**0.5)/2)**2; R=7.5; H=20.0; T0=time.time()
rho=float(sys.argv[1]) if len(sys.argv)>1 else 1.0
XF=Af.make_world(rho,H+8.0,R); WF=Ru.World(XF,rho,M,H+8.0,R).order_setup(0.6); UF=WF.U_order; XF=WF.X
sub=XF[:,0]>=8.0; Xs=XF[sub].copy(); Xs[:,0]-=8.0; Us=UF[sub]; del WF
W=Ru.World(Xs,rho,M,H,R).order_setup(0.6); o=np.argsort(Xs[:,0]); U=Us[o]; assert np.allclose(W.X,Xs[o])
t=W.X[:,0]; lev=lambda phi: Af.level_hinv(W.at,phi) if np.all(np.isfinite(phi)) else np.nan
print('ρ=%g: событий %d; поле ядра заранее: U/U_своё (r 2–5, t<4) = %.2f   %.0f с'%(rho,len(W.X),U[(np.linalg.norm(W.X[:,1:],axis=1)>2)&(np.linalg.norm(W.X[:,1:],axis=1)<5)&(t<4)].mean()/min(W.U_order[(np.linalg.norm(W.X[:,1:],axis=1)>2)&(np.linalg.norm(W.X[:,1:],axis=1)<5)&(t<4)].mean(),-1e-9),time.time()-T0),flush=True)
E_c=Af.cont_level_hinv(M,R,H); print('непрерывная теория, тот же прибор: %.4f'%E_c,flush=True)
E_A=Af._fixed_point(lambda E: lev(W.run(-(2*E*U-U*U),f=W.f_order)),0.85*M,tol=3e-5,it=10); print('A. канон + вставка при E: %.4f   %.0f с'%(E_A,time.time()-T0),flush=True)
phi=Ru.run_phase(W,U,t); E_B=lev(np.conj(phi)); E_anti=lev(phi)
from goldlab import hinv as Hv
for nm,p in (('частица (conj)',np.conj(phi)),('канон+E',W.run(-(2*E_A*U-U*U),f=W.f_order))):
    Y,dtb=Af.shell_channels(W.at,p); om,ga,w=Hv.pencil(Y,dtb,10); print('   моды %s: '%nm+'  '.join('ω=%+.4f γ=%+.3f a=%.2g'%(a,b,c) for a,b,c in zip(om,ga,w)),flush=True)
print('B. БЕЗ E — фаза поля на каждом шаге по часам ядра: %.4f (античастица: %s)   %.0f с'%(E_B,'%.4f'%E_anti if np.isfinite(E_anti) else 'нет связанной',time.time()-T0),flush=True)
print('   разница B − A: %+.4f (%+.1f %%); к непрерывной: A %+.1f %%, B %+.1f %%'%(E_B-E_A,100*(E_B-E_A)/E_A,100*(E_A/E_c-1),100*(E_B/E_c-1)),flush=True)

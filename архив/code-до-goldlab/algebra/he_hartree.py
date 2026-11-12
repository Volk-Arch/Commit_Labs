"""Сверка «гелия» 3+1 на том же кристалле без эталона извне: среднее поле (Хартри) — каждый электрон в поле ядра + поле облака другого,
поле облака — правилом 5 по связям (как J). Итерации до самосогласования. Энергия пары E_H = 2ε − J_H (двойной счёт отталкивания вычтен).
В нерелятивистском гелии Хартри (–Фок) забирает почти всё: (сдвиг ХФ)/(первый порядок) = 0.911 при точном 0.877."""
import sys, os, math, numpy as np
sys.path.insert(0,'/home/claude/goldlab')
os.environ.setdefault('HW','18')
exec(open('/home/claude/code/algebra/he_lin.py').read().split("A=np.eye(n)-G*(-(2*E0*U")[0])
sh=np.linspace(0,4.5,10); k_=np.digitize(r,sh)-1; win=(t>2.0)&(t<H-1.0)
def phi_U(E,Uv):
    A=np.eye(n)-G*(-(2*E*Uv-Uv*Uv)/rho)[None,:]; return solve_triangular(A,Gf,lower=True,unit_diagonal=True,check_finite=False)
def lev_U(phi):
    Y=np.array([binned(t[sel&(kk==k)],phi[sel&(kk==k)].astype(complex)) for k in range(6)])
    om_,ga_,w_=Hv.pencil(Y,0.25,10); msk=(om_>0.4)&(om_<1.0); return om_[np.nonzero(msk)[0][0]]
def fixed_U(Uv,E=0.9):
    E1=E; w1=lev_U(phi_U(E1,Uv)); E2=w1; w2=lev_U(phi_U(E2,Uv))
    for it in range(10):
        F1=w1-E1; F2=w2-E2
        if abs(F2)<1e-5 or F2==F1: break
        E3=E2-F2*(E2-E1)/(F2-F1); E1,w1=E2,w2; E2=E3; w2=lev_U(phi_U(E2,Uv))
    return E2, phi_U(E2,Uv)
def cloud(phi,E):
    hk=np.zeros(len(sh)-1,complex)
    for k in range(len(sh)-1):
        s_=win&(k_==k)
        if s_.sum()<12: continue
        Am=np.c_[np.exp(1j*t[s_]*E),np.exp(-1j*t[s_]*E),np.ones(s_.sum()),t[s_]]; hk[k]=np.linalg.lstsq(Am,phi[s_],rcond=None)[0][0]
    hr=np.abs(hk); wcl=np.where((t>3)&(k_>=0)&(k_<len(hk)),hr[np.clip(k_,0,len(hk)-1)]**2,0.0)
    Tsp=np.ptp(t); rbar=n/(4/3*np.pi*R**3*Tsp); gcl=wcl*rbar*Tsp/max(wcl.sum(),1e-30)
    gW=gcl if same else gcl[o]; return wcl, gW
mJ=(t>6)
for lam in [float(v) for v in os.environ.get('LAMH','0.25,0.5,1.0').split(',')]:
    E,ph=fixed_U(U); wcl,gW=cloud(ph,E)
    Ue=Wl.field_links(gW,lam*ae); Ue=Ue if same else Ue[io]; J1=-(wcl[mJ]*Ue[mJ]).sum()/wcl[mJ].sum()
    Uh=np.zeros(n); mix=0.6
    for it in range(12):
        UeN=Wl.field_links(gW,lam*ae); UeN=UeN if same else UeN[io]; Uh=(1-mix)*Uh+mix*(-UeN)   # отталкивание: поле облака той же силы со знаком +
        Eh,ph=fixed_U(U+Uh,E); wcl,gW=cloud(ph,Eh)
        JH=(wcl[mJ]*Uh[mJ]).sum()/wcl[mJ].sum()
        if it>2 and abs(Eh-E)<2e-5: break
        E=Eh
    EH=2*Eh-JH
    print('λ = %.2f: ε(Хартри) = %.5f, J_H = %.4f, E_пары = 2ε − J_H = %.5f; сдвиг от 2E0 (%.5f) = %+.4f; первый порядок λJ = %.4f; отношение %.3f'%(
        lam,Eh,JH,EH,2*E0,EH-2*E0,J1,(EH-2*E0)/J1),flush=True)

"""§462: рождение пар в 3+1 оператором порядка на срезе: H = Σ Γ_a ⊗ iD_a + β·m (world.threads.order_op), море — отрицательная часть спектра; поле вдоль x — фаза e^{iA(x_i − x_j)} на звеньях нитей оси x;
Запуск: python pairs31_schw.py ПОЛУРЁБРО МАССА (все|глубокие) E1,E2,... ВКЛЮЧЕНИЕ — по 4–25 мин на точку поля (срез ±3.5, 437 событий).
эволюция Кранка — Николсона; пары — заселённость положительной части после выключения (A_кон снимается калибровкой, края открытые)."""
import sys, math, time, numpy as np, scipy.sparse as sp, scipy.linalg as sl
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from goldlab.world.core import crystal, r_for_density
from goldlab.world.threads import gammas, threads
RAMP=float(sys.argv[5]) if len(sys.argv)>5 else 12.0
ECUT=float(os.environ.get('ECUT', 2.0)) if 'os' in dir() else 2.0
C=float(sys.argv[1]) if len(sys.argv)>1 else 3.5; M=float(sys.argv[2]) if len(sys.argv)>2 else 0.6; DEEP=sys.argv[3] if len(sys.argv)>3 else 'все'
r=r_for_density(1.0,4); X4=crystal([(-1e-9,1e-9)]+[(-C,C)]*3,r); X=X4[:,1:]; N=len(X); T0=time.time()
from goldlab.world.core import numbers
G=gammas(4); d=G[0].shape[0]
def Dparts():
    parts=[]
    for a in range(3):
        r_,c_,v_=[],[],[]
        for g in threads(X,a):
            i,j=np.meshgrid(np.arange(len(g)),np.arange(len(g)),indexing='ij'); ok=i!=j
            r_.append(g[i[ok]]); c_.append(g[j[ok]]); v_.append((-1.0)**(i[ok]-j[ok])/(i[ok]-j[ok]))
        parts.append((np.concatenate(r_),np.concatenate(c_),np.concatenate(v_)))
    return parts
P=Dparts()
if DEEP=='все': mass=np.full(N,M)
else:                                                                       # масса только на глубоких событиях (тень в шаре r/τ)
    from goldlab.world.core import TAU
    sh=np.zeros(N)
    for k in range(3):
        c,cp=numbers(X[:,k].min()-1,X[:,k].max()+1,-r,r); lut=dict(zip(np.round(c,9),cp)); sh+=np.array([lut[v] for v in np.round(X[:,k],9)])**2
    mass=np.where(sh<=(r/TAU)**2,M,0.0)
def H_of(A):
    H=np.zeros((N*d,N*d),complex)
    for a,(r_,c_,v_) in enumerate(P):
        ph=np.exp(1j*A*(X[r_,0]-X[c_,0])) if a==0 else 1.0
        D=sp.csr_matrix((1j*v_*ph,(r_,c_)),shape=(N,N)); H+=sp.kron(D,sp.csr_matrix(G[a])).toarray()
    H+=np.kron(np.diag(mass),G[3]); return (H+H.conj().T)/2
H0=H_of(0.0); E0,V0=np.linalg.eigh(H0); gap=np.abs(E0).min()
sea=V0[:,E0<0]; up=V0[:,E0>0]
print('срез 3+1 ±%.1f: точек %d, размер %d, масса %.2f (%s), щель %.4f, море %d   %.0f с'%(C,N,N*d,M,DEEP,gap,sea.shape[1],time.time()-T0),flush=True)
gx=np.repeat(X[:,0],d)
rows=[]
for Ef in [float(x) for x in (sys.argv[4] if len(sys.argv)>4 else '0.15,0.2,0.3,0.45').split(',')]:
    dt=0.25; T=int(round(2.0/Ef/dt)); R=int(round(RAMP/dt))
    Et=np.array([min(1.0,np.sin(np.pi/2*min(t,T+2*R-1-t)/R)**2) if (t<R or t>=T+R) else 1.0 for t in range(T+2*R)])*Ef
    A=0.0; Psi=sea.copy()
    for t in range(len(Et)):
        A_mid=A+Et[t]*dt/2; H=H_of(A_mid); I=np.eye(N*d)
        lu=sl.lu_factor(I+0.5j*dt*H); Psi=sl.lu_solve(lu,(I-0.5j*dt*H)@Psi); A+=Et[t]*dt
    Psi=Psi*np.exp(-1j*A*gx)[:,None]                                          # снять калибровку A_кон
    w=(np.abs(up.conj().T@Psi)**2).sum(1); Eu=E0[E0>0]; n_up=w.sum(); n_lo=w[Eu<ECUT].sum(); rows.append((Ef,n_lo/A))   # пары у щели (E < ECUT) — физические; у края зоны — перескок через край (решётка)
    print('   E = %.3f (шагов %d, A_кон %.2f): пар %.4f (у щели, E < %.1f: %.4f; у края зоны: %.4f), у щели на единицу набега %.4f   %.0f с'%(Ef,len(Et),A,n_up,ECUT,n_lo,n_up-n_lo,n_lo/A,time.time()-T0),flush=True)
x=np.array([1/e for e,_ in rows]); y=np.log([n for e,n in rows]); a,b=np.polyfit(x,y,1)
print('   наклон ln(пар на набег) по 1/E: %.3f; −π·щель² = %.3f'%(a,-math.pi*gap*gap))

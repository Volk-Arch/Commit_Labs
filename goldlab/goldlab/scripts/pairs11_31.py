"""§461: рождение пар из моря в поле — прогулка уголками 1+1 на кристалле (qwalk_31). Море — вся нижняя зона квазиэнергий оператора шага; поле — однородное, через фазу на сдвигах
(A(t) = −∫E dt, плавно включается и выключается). Пары — заселённость верхней зоны после выключения; физические (k ≈ 0) и удвоители прогулки (k ≈ π) — по импульсу.
Сверка — формула Швингера для 1+1: вероятность рождения на моду P = e^{−πm²/E}, наклон ln P по 1/E равен −πm². Запуск: python pairs11_31.py [L]."""
TAU=(1+5**.5)/2
import numpy as np, scipy.sparse as sp, time, sys
def U_of(theta,A):
    L=len(theta); c,s=np.cos(theta),np.sin(theta); j=np.arange(L); jp=(j+1)%L; jm=(j-1)%L
    eR=np.exp(1j*A); eL=np.exp(-1j*A)
    rows=np.concatenate([jp,jp,L+jm,L+jm]); cols=np.concatenate([j,L+j,j,L+j])
    vals=np.concatenate([eR*c,eR*(-1j*s),eL*(-1j*s),eL*c])
    return sp.csr_matrix((vals,(rows,cols)),shape=(2*L,2*L))
def bands(theta,A):
    w,V=np.linalg.eig(U_of(theta,A).toarray()); E=-np.angle(w); return E,V
def run(theta,E_field,T):
    L=len(theta); E0,V0=bands(theta,0.0); sea=V0[:,E0<0]                       # заполненное море: нижняя зона
    U=None; Psi=sea.copy()
    R=T//4; Et=np.array([E_field*min(1.0,np.sin(np.pi/2*min(t,T+2*R-t)/R)**2) if (t<R or t>T+R) else E_field for t in range(T+2*R)])  # плавно включить и выключить
    A=-np.cumsum(Et)
    for t in range(len(Et)): Psi=U_of(theta,A[t])@Psi
    E1,V1=bands(theta,A[-1]); up=V1[:,E1>0]; T=len(Et); E_field=-A[-1]/T
    # V1 не обязательно унитарна (eig), ортонормируем верхнюю зону
    Q,_=np.linalg.qr(up); amp=Q.conj().T@Psi; occ=Q@amp                           # проекция моря на верхнюю зону
    rho=occ@occ.conj().T
    k=2*np.pi*np.fft.fftfreq(L); j=np.arange(L); F=np.exp(-1j*np.outer(k,j))/np.sqrt(L)
    nk=np.real(np.einsum('ki,ij,kj->k',F,rho[:L,:L],F.conj())+np.einsum('ki,ij,kj->k',F,rho[L:,L:],F.conj()))
    kk=k+E_field*T                                                               # кинетический импульс сдвинут полем
    kk=(kk+np.pi)%(2*np.pi)-np.pi
    phys=nk[np.abs(kk)<np.pi/2].sum(); dbl=nk[np.abs(kk)>=np.pi/2].sum()
    return phys,dbl
L=int(sys.argv[1]) if len(sys.argv)>1 else 400; j=np.arange(L); frac=(j*TAU)%1.0
for nm,theta,m in (('везде θ=0.2',np.full(L,0.2),0.2),('глубокие p=0.4, θ=0.5',np.where(frac<0.4,0.5,0.0),None)):
    if m is None:
        E0,_=bands(theta,0.0); m=np.abs(E0).min()
    print('%s: щель m = %.4f' % (nm,m),flush=True)
    rows=[]
    for Ef in (0.014,0.018,0.024,0.032,0.044,0.06):
        T=int(round(1.0/Ef)); phys,dbl=run(theta,Ef,T); R=T//4; dk=Ef*(T+R); Nmodes=L*dk/(2*np.pi)
        P=phys/Nmodes; rows.append((1/Ef,np.log(P)))
        print('   E = %.3f: пар (у k≈0) %.3f, удвоитель %.3f; P = %.4f; Швингер e^{−πm²/E} = %.4f' % (Ef,phys,dbl,P,np.exp(-np.pi*m*m/Ef)),flush=True)
    x,y=np.array(rows).T; a,b=np.polyfit(x,y,1); print('   наклон ln P по 1/E: %.4f (Швингер −πm² = %.4f); множитель e^b = %.3f' % (a,-np.pi*m*m,np.exp(b)),flush=True)
print('рождение пар 1+1: готово')

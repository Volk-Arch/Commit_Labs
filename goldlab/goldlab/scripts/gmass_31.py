"""К7д: где живут три поколения в тонком пространстве и что это даёт массам (журнал `track31-doc` §135). Векторы тройки (24 моды) с шести осей в её нуль-точке (ε = 0.01, M = 11.7195,
сохранены прогоном `k7c6_31`): разделение по плоскостям (оператор прыжка вдоль осей плоскости), профили плотности трёх видов и их перекрытия. Если поле масс — квадрат состояния χ,
лежащего в пространстве поколений, массы задаёт тензор перекрытий ∫f_i f_j f_k f_l: при плотностном приближении M = A'|a|²·1 + 2A' a aᵀ + (C' − 3A')·diag(a²), A'/C' = перекрытие."""
import os, sys, time, numpy as np, scipy.linalg as la, scipy.sparse as sp
sys.path.insert(0,'/home/claude/goldlab/goldlab/scripts')
from k10_31 import thin_set
from k10b_31 import dirac, edges
T0=time.time(); eps=0.01; M=11.7195
r,c,cp,I,w=thin_set(0.24); H0,G7,d=dirac(c,I,w,1.0); Y=c[I]; n=len(I)
P=sum(Y[:,2*j]**2*Y[:,2*j+1]**2 for j in range(3)); P=P-P.mean(); Vp=(sp.kron(sp.diags(P),sp.identity(d))@G7).tocsr()
H=(H0-M*G7-eps*Vp).tocsr()
X=np.load(os.environ.get('WARM', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'work', 'k7c6_Xe.npy'))); Q,_=np.linalg.qr(X)
A=Q.conj().T@(H@Q); A=(A+A.conj().T)/2; ev,U=la.eigh(A); o=np.argsort(np.abs(ev)); ev=ev[o]; U=U[:,o]
print('Ritz |λ| низшие:',' '.join('%.1e'%abs(x) for x in ev[:28]),flush=True)
V=Q@U[:,:24]
E=edges(c,I)
hops=[]
for ax in range(6):
    R=[];C=[]
    for i,j,a_,h in E:
        if a_==ax: R+=[i,j]; C+=[j,i]
    A_=sp.csr_matrix((np.ones(len(R)),(R,C)),shape=(n,n)); hops.append(sp.kron(A_,sp.identity(d)).tocsr())
B=[V.conj().T@((hops[2*j]+hops[2*j+1])@V) for j in range(3)]
# одновременная диагонализация: случайная комбинация
rng=np.random.default_rng(1); Cmb=sum(rng.normal()*b for b in B); Cmb=(Cmb+Cmb.conj().T)/2; e,W=la.eigh(Cmb)
Z=V@W
lab=[]; 
for k in range(24):
    z=Z[:,k]; vals=[np.real(z.conj()@((hops[2*j]+hops[2*j+1])@z)) for j in range(3)]; lab.append(int(np.argmin(vals)))
print('метки плоскостей по модам:',lab,flush=True)
dens=np.zeros((3,n))
for k in range(24):
    dens[lab[k]]+=(np.abs(Z[:,k])**2).reshape(n,d).sum(1)
cnt=np.bincount(lab,minlength=3); print('мод на плоскость:',cnt,flush=True)
dens/=dens.sum(1,keepdims=True)
O=dens@dens.T; print('перекрытия плотностей O_ij (норм. к диагонали):'); print(np.round(O/np.sqrt(np.outer(np.diag(O),np.diag(O))),3))
# где живёт вид j: доля веса на осях своей плоскости с |y|=τ
TAU=(1+5**.5)/2
for j in range(3):
    own=np.isclose(np.abs(Y[:,2*j]),TAU)|np.isclose(np.abs(Y[:,2*j+1]),TAU); oth=np.zeros(n,bool)
    for jj in range(3):
        if jj!=j: oth|=np.isclose(np.abs(Y[:,2*jj]),TAU)|np.isclose(np.abs(Y[:,2*jj+1]),TAU)
    print('вид %d: доля на краю своей плоскости %.3f, на краю чужих %.3f'%(j,dens[j][own].sum(),dens[j][oth].sum()))
ov=float((O/np.sqrt(np.outer(np.diag(O),np.diag(O))))[0,1]); Cp,Ap=1.0,ov
for nm,a in (('χ в одном поколении',np.array([0,0,1.0])),('χ симметричен',np.ones(3)/3**.5)):
    Mm=Ap*(a@a)*np.eye(3)+2*Ap*np.outer(a,a)+(Cp-3*Ap)*np.diag(a*a); m=np.sort(np.abs(np.linalg.eigvalsh(Mm)))
    print('К7д. %s: массы поколений (к наибольшей) %s; отношение крайних %.2f'%(nm,' / '.join('%.3f'%(x/m[-1]) for x in m),m[-1]/max(m[0],1e-12)),flush=True)
print('К7д-итог. перекрытие профилей разных видов %.3f — иерархия из перекрытий не больше ×%.1f (в природе 10²–10⁵)   %.0f с'%(ov,1/ov if ov>0 else 0,time.time()-T0))

"""(гладкий пинок) «ГЕЛИЙ» 3+1 НА P×P: два электрона (одна масса) в поле ядра-цепочки по связям (заряд Z·α_e) + отталкивание друг от друга обменом светом по связям (α_e).
Каждый электрон движется в поле ядра — пропагатор «одет» точно: G^U = (I − G·B)⁻¹G (треугольное обращение); пара — G^U⊗G^U + обмен K. Пространственно
симметричный источник (синглет, основное состояние) остаётся симметричным сам. Проверка: B(He)/(2·B(одного электрона)) против точного нерелятивистского 2.9037/4 = 0.726 (Z = 2).
(Ниже — описание машины P×P.)
Ф8, второй шаг: взаимодействие — обмен светом по связям между событиями двух частиц (модель Вика–Каткоски: скаляры, обменивающиеся безмассовым скаляром), а не мгновенная вставка.
Ядро на паре K(x1,x2) = λ·½c·([x2 ⋖ x1] + [x1 ⋖ x2])/ρ², λ = 16π·m1·m2·α (нерелятивистский предел — Кулон с α). Вещественно, без i.
(Ниже — прежнее описание марша.)
: две частицы на порядке P×P, свободно — G1⊗G2 (у каждой своя масса), взаимодействие — вставка на парах
почти одновременных событий |t1 − t2| < Δ/2 (окно по часам центра масс), B = κ·4·m1·m2·V(r12)/(ρ²Δ). Марш по x1 (внешний), строка ψ(x1,·) =
Σ G1(x1,y1)·V(y1,·), V(y1,·) = S(y1,·)G2ᵀ; S живёт в полосе одновременности — стоимость ~N³/2 в BLAS, а не N⁴.
Проверка: связь пары против одной частицы приведённой массы μ в том же поле, тем же прибором (малый мир, плотные матрицы)."""
import sys, math, time, numpy as np
sys.path.insert(0,'/home/claude/goldlab')
from goldlab import worlds as Wd, hinv as Hv
from scipy.special import j1
rho=1.0; al=float(__import__('os').environ.get('ALPHA','0.8')); a=0.5; H=12.0; R=5.0; Dl=0.4; T0=time.time(); c=math.sqrt(rho)/(2*math.pi*math.sqrt(6))
X=Wd.gold31(rho,'cylinder',H=H,Rc=R,Rs=50.0).X; X=np.ascontiguousarray(X[np.argsort(X[:,0],kind='stable')]); n=len(X); t=X[:,0]-X[:,0].min()
Cb=np.zeros((n,n),bool)
for i0 in range(0,n,2000):
    d=X[i0:i0+2000,None,:]-X[None,:,:]; Cb[i0:i0+2000]=((d[...,0]>0)&(d[...,0]**2-(d[...,1:]**2).sum(-1)>1e-12))
Cf=Cb.astype(np.float32); L=Cb&((Cf@Cf)==0); del Cf
TAU=np.zeros((n,n),np.float32)
for i0 in range(0,n,2000):
    d=X[i0:i0+2000,None,:]-X[None,:,:]; TAU[i0:i0+2000]=np.sqrt(np.maximum(d[...,0]**2-(d[...,1:]**2).sum(-1),0))
r=np.linalg.norm(X[:,1:],axis=1)
def Gm(m):
    G=np.where(Cb,-m*j1(m*TAU)/(4*np.pi*np.maximum(TAU,1e-12)),0.0); G[L]+=c; return G       # G[x,y], y ≺ x
from goldlab import rules31 as Ru
Wl=Ru.World(X,rho,1.0,H,R); g,_=Ru.nucleus(Wl.X,1.0); ULw=Wl.field_links(g,al); o=np.argsort(X[:,0]); UL=ULw[np.argsort(o)] if not np.allclose(Wl.X,X) else ULw; del Wl
print('N=%d; поле ядра по связям у r∈[2,3]: U·r = %.3f (α = %.2f)   %.0f с'%(n,np.mean((UL*r)[(r>2)&(r<3)&(t>4)]),al,time.time()-T0),flush=True)
def read(Y,dtb,target,tag,lo=0.7,hi=2.0):
    Y=0.5*(Y[:,:-1]+Y[:,1:])                    # сглаживание по двум бинам: гасит гребёнку на частоте Найквиста
    k0=int(2.5/dtb); om,ga,w=Hv.pencil(Y[:,k0:-1],dtb,14); ok=(np.abs(om)>lo*target)&(np.abs(om)<hi*target)&(np.abs(ga)<0.3)
    print('      %s моды: '%tag+' '.join('%+.3f/%+.2f/%.2g'%(o,g,a_) for o,g,a_ in zip(om,ga,w)),flush=True)
    return abs(om[np.nonzero(ok)[0][0]]) if ok.any() else np.nan
def chan(vals,dist,tim,nsh=5,Rmax=5.0,dtb=float(__import__("os").environ.get("DTB","0.5"))):
    sh=np.linspace(0,Rmax,nsh+1); nb=int(tim.max()/dtb)+1; kb=np.minimum((tim/dtb).astype(int),nb-1); b=np.digitize(dist,sh)-1; ok=(b>=0)&(b<nsh)
    Y=np.zeros((nsh,nb),complex); C_=np.zeros((nsh,nb)); np.add.at(Y,(b[ok],kb[ok]),vals[ok]); np.add.at(C_,(b[ok],kb[ok]),1)
    return Y/np.maximum(C_,1)*(4/3*np.pi*(sh[1:]**3-sh[:-1]**3))[:,None], dtb
from scipy.linalg import solve_triangular
def dressed(m,UN):
    G=Gm(m); B=-2*m*UN/rho
    return solve_triangular(np.eye(n)-G*B[None,:],G,lower=True,unit_diagonal=True)
def chan2(vals,d12,tim,nsh=4,Rmax=5.0,dtb=0.5):
    """каналы — пары слоёв (r1, r2): 16 каналов, среднее × объёмы слоёв."""
    sh=np.linspace(0,Rmax,nsh+1); nb=int(tim.max()/dtb)+1; kb=np.minimum((tim/dtb).astype(int),nb-1)
    b1=np.digitize(d12[:,0],sh)-1; b2=np.digitize(d12[:,1],sh)-1; ok=(b1>=0)&(b1<nsh)&(b2>=0)&(b2<nsh); ch=b1*nsh+b2
    Y=np.zeros((nsh*nsh,nb),complex); C_=np.zeros((nsh*nsh,nb)); np.add.at(Y,(ch[ok],kb[ok]),vals[ok]); np.add.at(C_,(ch[ok],kb[ok]),1)
    vol=4/3*np.pi*(sh[1:]**3-sh[:-1]**3); V2=np.outer(vol,vol).ravel()
    return Y/np.maximum(C_,1)*V2[:,None], dtb
def run_pair(G1,G2,lam,tag,ref=None,blk=256):
    G2T=G2.T.copy(); Vm=np.zeros((n,n),complex); vals=[]; dists=[]; tims=[]
    for b0 in range(0,n,blk):
        b1=min(n,b0+blk); Pblk=G1[b0:b1,:b0]@Vm[:b0,:] if b0>0 else np.zeros((b1-b0,n),complex)
        for x1 in range(b0,b1):
            psi=Pblk[x1-b0]+(G1[x1,b0:x1]@Vm[b0:x1,:] if x1>b0 else 0)
            band=np.nonzero(np.abs(t-t[x1])<Dl/2)[0]
            S=np.zeros(len(band),complex)
            if t[x1]<2.0: S+=ENV(t[x1])*np.exp(-KP*r[x1])*np.where(t[band]<2.0,ENV(t[band])*np.exp(-KP*r[band]),0)*Dl
            Vm[x1,:]=S@G2T[band,:]
            if lam!=0.0:
                lk_=np.nonzero(L[x1,:]|L[:,x1])[0]; Vm[x1,:]+=(lam*0.5*c/rho**2*psi[lk_])@G2T[lk_,:]
            vals.append(psi[band]); dists.append(np.c_[np.full(len(band),r[x1]),r[band]]); tims.append(0.5*(t[x1]+t[band]))
    Y,dtb=chan2(np.concatenate(vals),np.concatenate(dists),np.concatenate(tims))
    return read(Y,dtb,ref or 2.0,tag,*((0.6,0.999) if ref else (0.7,2.0)))
def run_single(Gx,tag,ref=None):
    src=np.where(t<2.0,ENV(t)*np.exp(-KP*r),0).astype(complex); phi=Gx@src
    Y,dtb=chan(phi,r,t); return read(Y,dtb,ref or 1.0,tag,*((0.6,0.999) if ref else (0.7,2.0)))
ENV=lambda tt: np.exp(-((tt-1.0)/0.5)**2)        # гладкий во времени пинок: не будит паразитные моды зерна
m=1.0; ae=float(__import__('os').environ.get('AE','0.3')); Z=2.0; KP=Z*ae*m
UN=UL*Z*ae/al                                     # поле ядра с зарядом Z·α_e (UL посчитано при α = al)
G0=Gm(m); GU=dressed(m,UN)
s0=run_single(G0,'один свободно'); s1=run_single(GU,'один в поле ядра',ref=s0); B1=s0-s1
w0=run_pair(G0,G0,0.0,'пара свободно'); w1=run_pair(GU,GU,0.0,'пара в поле, без отталкивания',ref=w0)
w2=run_pair(GU,GU,-16*np.pi*m*m*ae,'пара в поле + отталкивание',ref=w0)
print('Z=%.0f, α_e=%.2f (ядро %.2f): один электрон B = %.4f; пара без отталкивания B = %.4f (ожидание 2B = %.4f); «гелий» B = %.4f; B(He)/2B = %.3f (точное нерелятивистское для Z=2: 0.726)   %.0f с'%(
    Z,ae,Z*ae,B1,w0-w1,2*B1,w0-w2,(w0-w2)/(2*B1),time.time()-T0),flush=True)

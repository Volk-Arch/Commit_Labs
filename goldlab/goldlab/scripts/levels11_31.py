"""§416: «до» и «после» поворота на соседних уровнях итератора? Дирак 1+1 на цепочке Фибоначчи: R на уровне 0, L на уровне 1 (начала тайлов L — растянутая в τ копия) против обоих на одном уровне. Сценарий для журнала, в реестр не внесён."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
tau=(1+5**.5)/2
def fib_word(n):
    a,b='L','LS'
    for _ in range(n): a,b=b,b+a
    return b
def chain(word):
    h=np.array([tau if c=='L' else 1.0 for c in word]); x=np.concatenate([[0],np.cumsum(h)[:-1]]); return x,h,h.sum()
def hop(n,h,sign):
    # (−i·sign/2h)(|i+1><i| − h.c.) на кольце
    r=np.arange(n); c=(r+1)%n; v=-1j*sign/(2*h)
    M=sp.csr_matrix((v,(c,r)),shape=(n,n)); return M+M.conj().T
def gap(H,k=6): return np.sort(np.abs(sla.eigsh(H.tocsc(),k=k,sigma=1e-6,return_eigenvectors=False)))
w=fib_word(14); x0,h0,Ltot=chain(w); n0=len(x0)
# уровень 1: начала тайлов L — растянутая в τ копия цепочки
idx1=np.array([i for i,c in enumerate(w) if c=='L']); x1=x0[idx1]; h1=np.diff(np.concatenate([x1,[x1[0]+Ltot]])); n1=len(x1)
print('точек: уровень 0 %d, уровень 1 %d (отношение %.4f, τ = %.4f); шаги уровня 1: %s'%(n0,n1,n0/n1,tau,np.unique(np.round(h1,4))))
for th in (0.02,0.05):
    # A: R и L на уровне 0, повороты в точках уровня 1
    H=sp.bmat([[hop(n0,h0,+1),None],[None,hop(n0,h0,-1)]]).tolil()
    for i in idx1: H[i,n0+i]+=th; H[n0+i,i]+=th
    gA=gap(H)[0]
    # B: R на уровне 0, L на уровне 1, повороты в общих точках
    H=sp.bmat([[hop(n0,h0,+1),None],[None,hop(n1,h1,-1)]]).tolil()
    for j,i in enumerate(idx1): H[i,n0+j]+=th; H[n0+j,i]+=th
    gB=gap(H)[0]
    # C: R и L на уровне 1 (всё в копии), повороты везде на уровне 1
    H=sp.bmat([[hop(n1,h1,+1),None],[None,hop(n1,h1,-1)]]).tolil()
    for j in range(n1): H[j,n1+j]+=th; H[n1+j,j]+=th
    gC=gap(H)[0]
    print('θ = %.2f: щель A (оба на уровне 0) %.5f; B (R на 0, L на 1) %.5f; C (оба на 1) %.5f | B/A = %.4f = τ^%.3f; C/A = %.4f = τ^%.3f'%(th,gA,gB,gC,gB/gA,np.log(gB/gA)/np.log(tau),gC/gA,np.log(gC/gA)/np.log(tau)))
print('--- плотный спектр, B: сколько почти нулевых и где начинается масса')
for th in (0.02,0.05,0.1):
    H=sp.bmat([[hop(n0,h0,+1),None],[None,hop(n1,h1,-1)]]).tolil()
    for j,i in enumerate(idx1): H[i,n0+j]+=th; H[n0+j,i]+=th
    e=np.sort(np.abs(np.linalg.eigvalsh(H.toarray())))
    HA=sp.bmat([[hop(n0,h0,+1),None],[None,hop(n0,h0,-1)]]).tolil()
    for i in idx1: HA[i,n0+i]+=th; HA[n0+i,i]+=th
    eA=np.sort(np.abs(np.linalg.eigvalsh(HA.toarray())))
    print('θ=%.2f B: |E| < θ/10: %d; |E| по порядку (0, 600, 610, 620, 640): %s | A: первые %s'%(th,(e<th/10).sum(),np.round(e[[0,600,610,620,640]],5),np.round(eA[:3],5)))

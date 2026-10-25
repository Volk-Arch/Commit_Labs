"""К7е: киральность тройки — в какую сторону каждая мода проходит через нуль при росте массы стенки (dλ/dM = −⟨Γ₇⟩, теорема Гельмана — Фейнмана; в вырожденной группе —
собственные числа −PΓ₇P). Сравнение: тройка в своей точке (6 осей, ε = 0.01, M = 11.7195, векторы `k7c6_31`) и одно поколение — на 4 осях (§133: ⟨Γ₇⟩ ±0.29, 2 + 2); на 6 осях обратная итерация в M₁* не помещается в память (ONE=1 — только на большой машине) (журнал `track31-doc` §136)."""
import os, sys, time, numpy as np, scipy.linalg as la, scipy.sparse as sp, scipy.sparse.linalg as sla
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from k10_31 import thin_set
from k10b_31 import dirac, edges
T0 = time.time(); eps = 0.01
r, c, cp, I, w = thin_set(0.24); H0, G7, d = dirac(c, I, w, 1.0); Y = c[I]; n = len(I)
P = sum(Y[:, 2*j]**2 * Y[:, 2*j+1]**2 for j in range(3)); P = P - P.mean(); Vp = (sp.kron(sp.diags(P), sp.identity(d)) @ G7).tocsr()
E = edges(c, I); hops = []
for ax in range(6):
    R = []; C = []
    for i, j, a_, h in E:
        if a_ == ax: R += [i, j]; C += [j, i]
    hops.append(sp.kron(sp.csr_matrix((np.ones(len(R)), (R, C)), shape=(n, n)), sp.identity(d)).tocsr())
def slopes(V, tag, split):
    S = V.conj().T @ (G7 @ V); S = (S + S.conj().T) / 2
    if split:                                                                       # общий базис: Γ₇ и прыжки по плоскостям коммутируют в группе — диагонализуем их сумму с весами
        rng = np.random.default_rng(3); B = sum(rng.normal() * (V.conj().T @ ((hops[2*j] + hops[2*j+1]) @ V)) for j in range(3)); B = (B + B.conj().T) / 2
        _, U = la.eigh(S * 10 + B); g = np.real(np.einsum('ik,ij,jk->k', U.conj(), S, U))
    else:
        g, U = la.eigh(S)
    Z = V @ U
    up = int((g < -1e-3).sum()); dn = int((g > 1e-3).sum())
    print('%s: %d мод; наклоны dλ/dM = −⟨Γ₇⟩: %s; вверх %d, вниз %d' % (tag, V.shape[1], ' '.join('%+.3f' % (-x) for x in g), up, dn), flush=True)
    if split:
        lab = [int(np.argmin([np.real(z.conj() @ ((hops[2*j] + hops[2*j+1]) @ z)) for j in range(3)])) for z in Z.T]
        for j in range(3):
            s = [-g[k] for k in range(len(g)) if lab[k] == j]
            print('  плоскость %d: %d мод, вверх %d, вниз %d, Σ наклонов %+.3f' % (j, len(s), sum(x > 0 for x in s), sum(x < 0 for x in s), sum(s)), flush=True)
    globals()['SL'] = float(np.abs(g).mean()); return up, dn
# тройка
M = 11.7195; H = (H0 - M*G7 - eps*Vp).tocsr()
X = np.load(os.environ.get('WARM', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'work', 'k7c6_Xe.npy'))); Q, _ = np.linalg.qr(X)
A = Q.conj().T @ (H @ Q); A = (A + A.conj().T)/2; ev, U = la.eigh(A); o = np.argsort(np.abs(ev)); V3 = Q @ U[:, o[:24]]
u3, d3 = slopes(V3, 'тройка (M = 11.7195)', True)
if os.environ.get('ONE', '0') == '1':
  # одно поколение
  M1 = 4.7653; H1 = (H0 - M1*G7).tocsr(); vals, vecs = sla.eigsh(H1, k=12, sigma=0.0, which='LM'); o = np.argsort(np.abs(vals))
  print('одно поколение: |λ| низшие', ' '.join('%.1e' % abs(x) for x in vals[o]), flush=True)
  k1 = int((np.abs(vals) < 1e-3).sum()); u1, d1 = slopes(vecs[:, o[:k1]], 'одно поколение (M₁* = 4.7653)', False)
print('К7е-итог. тройка: вверх %d / вниз %d (по %d + %d на вид), |наклон| %.3f   %.0f с' % (u3, d3, u3//3, d3//3, SL, time.time()-T0))

"""К7и-6: матрица масс тройки во втором порядке по полю, нечётному при повороте на 90° в своей плоскости (Q_j = y_{2j}·y_{2j+1}·Γ₇), на шести осях (журнал `track31-doc` §139).
Первый порядок на тройке равен нулю по симметрии; второй: H_eff = −P V R V P, R — обращение оператора вне тройки (уравнение Штернхаймера, MINRES).
По симметрии (перестановки плоскостей и знаки) у вида a: масса² ~ α·g_a² (поле своей плоскости) + β·Σ_{b≠a} g_b² (чужие) и связь видов a, b ~ γ·g_a g_b.
Векторы тройки уточняются одним шагом обратной итерации (вид 0, остальные — циклом плоскостей); коэффициенты считаются для вида 0. Долго (~1 ч на 2 ядрах)."""
import os, sys, time, numpy as np, scipy.linalg as la, scipy.sparse as sp, scipy.sparse.linalg as sla
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from k10_31 import thin_set
from k10b_31 import dirac, edges
from worldgen31 import gammas
T0 = time.time(); eb = 0.01; M = 11.7195
r, c, cp, I, w = thin_set(0.24); H0, G7, d = dirac(c, I, w, 1.0); Y = c[I]; n = len(I)
P = sum(Y[:, 2*j]**2 * Y[:, 2*j+1]**2 for j in range(3)); P = P - P.mean()
H = (H0 - M*G7 - eb*(sp.kron(sp.diags(P), sp.identity(d)) @ G7)).tocsr()
Qx = [(sp.kron(sp.diags(Y[:, 2*j] * Y[:, 2*j+1]), sp.identity(d)) @ G7).tocsr() for j in range(3)]
G, _ = gammas(6); G = [np.array(g, complex) for g in G]; sig = [(a + 2) % 6 for a in range(6)]
Lin = np.vstack([np.kron(np.eye(d), G[a].T) - np.kron(G[sig[a]], np.eye(d)) for a in range(6)]); _, s, Vh = la.svd(Lin); S = Vh[-1].conj().reshape(d, d); S = S / np.sqrt(np.abs((S @ S.conj().T)[0, 0]))
key = {tuple(v): i for i, v in enumerate(I)}; mp = np.empty(n, int)
for i, v in enumerate(I):
    u = [0] * 6
    for a in range(6): u[sig[a]] = v[a]
    mp[i] = key[tuple(u)]
Cop = sp.kron(sp.csr_matrix((np.ones(n), (mp, np.arange(n))), shape=(n, n)), sp.csr_matrix(S)).tocsr()
E = edges(c, I); hops = []
for ax in range(6):
    R_ = []; C_ = []
    for i, j, a_, h in E:
        if a_ == ax: R_ += [i, j]; C_ += [j, i]
    hops.append(sp.kron(sp.csr_matrix((np.ones(len(R_)), (R_, C_)), shape=(n, n)), sp.identity(d)).tocsr())
def triplet(Xs):
    Q = np.linalg.qr(Xs)[0]; A = Q.conj().T @ (H @ Q); A = (A + A.conj().T)/2; ev, U = la.eigh(A); o = np.argsort(np.abs(ev)); V = Q @ U[:, o[:24]]
    B = [V.conj().T @ ((hops[2*j] + hops[2*j+1]) @ V) for j in range(3)]; B = [(b + b.conj().T)/2 for b in B]
    _, W = la.eigh(sum((j + 1.3) * b for j, b in enumerate(B))); Z = V @ W
    lab = np.array([int(np.argmin([np.real(W[:, k].conj() @ B[j] @ W[:, k]) for j in range(3)])) for k in range(24)])
    return Z, lab, np.abs(ev[o[:24]]), np.linalg.norm(H @ V - V * ev[o[:24]], axis=0).max()
X = np.load(os.environ.get('WARM', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'work', 'k7c6_Xe.npy')))
Z, lab, lam, res = triplet(X); print('тройка: |λ| ≈ %.1e, невязка %.1e' % (lam.max(), res), flush=True)
for step in range(int(os.environ.get('NREF', '1'))):                               # обратная итерация для вида 0, остальные — циклом
    E0 = Z[:, lab == 0]; Yr = []
    for k in range(E0.shape[1]):
        y, info = sla.minres(H, E0[:, k], rtol=1e-10, maxiter=40000); Yr.append(y / np.linalg.norm(y))
    Yr = np.array(Yr).T; Z, lab, lam, res = triplet(np.hstack([Yr, Cop @ Yr, Cop @ (Cop @ Yr)]))
    print('уточнение %d: |λ| ≈ %.1e, невязка %.1e, мод на вид %s   %.0f с' % (step + 1, lam.max(), res, np.bincount(lab, minlength=3).tolist(), time.time() - T0), flush=True)
V = Z; proj = lambda x: x - V @ (V.conj().T @ x)
first = max(np.abs(V.conj().T @ (Q @ V)).max() for Q in Qx); print('первый порядок max|P Q_j P| = %.1e' % first, flush=True)
Aop = sla.LinearOperator(H.shape, matvec=lambda x: proj(H @ proj(x)), dtype=complex)
E0 = V[:, lab == 0]; E1 = V[:, lab == 1]; RQ = []
for l in range(3):
    cols = []
    for k in range(E0.shape[1]):
        b = proj(Qx[l] @ E0[:, k]); x, info = sla.minres(Aop, b, rtol=1e-10, maxiter=40000); cols.append(x)
        if k == 0: print('  Q_%d: невязка Штернхаймера %.1e   %.0f с' % (l, np.linalg.norm(Aop @ x - b) / np.linalg.norm(b), time.time() - T0), flush=True)
    RQ.append(np.array(cols).T)
blk = lambda A_, B_: A_.conj().T @ B_
Ta = -blk(Qx[0] @ E0, RQ[0]); Tb = -blk(Qx[1] @ E0, RQ[1]); Tb2 = -blk(Qx[2] @ E0, RQ[2]); Tg = -blk(Qx[1] @ E1, RQ[0])
for nm, T in (('α (своя плоскость)', Ta), ('β (чужая плоскость 1)', Tb), ('β (чужая плоскость 2)', Tb2)):
    Th = (T + T.conj().T)/2; e = la.eigvalsh(Th); print('%s: собственные числа 8×8 блока %s' % (nm, ' '.join('%+.4e' % x for x in e)), flush=True)
sv = la.svdvals(Tg); print('γ (связь вида 0 с видом 1 через g₀g₁): сингулярные числа %s' % ' '.join('%.4e' % x for x in sv), flush=True)
al = float(np.abs(la.eigvalsh((Ta + Ta.conj().T)/2)).mean()); be = float(np.abs(la.eigvalsh((Tb + Tb.conj().T)/2)).mean()); ga = float(sv.mean())
print('К7и-6-итог. α = %.4e, β = %.4e, γ = %.4e; β/α = %.3f, γ/α = %.3f   %.0f с' % (al, be, ga, be / al, ga / al, time.time() - T0))

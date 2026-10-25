"""К7з: различает ли решётка Z[τ] три поколения сама по себе, и что делает с ними неравное спаривание по плоскостям (журнал `track31-doc` §138).
(1) Точная симметрия: цикл плоскостей 0 → 1 → 2 (метки + спинор S, S Γ_a S† = Γ_σ(a)) — коммутирует ли с оператором; собственные числа тройки в симметризованном подпространстве
    (V, CV, C²V) — насколько они равны; профили видов — точные копии друг друга? классы F₄ = Z[τ]/2 координат по плоскостям с весом каждого вида.
(2) Неравное спаривание ε_j = ε̄ + δ·s_j, s = (1, 1, −2) (среднее не меняется): нуль вида j сдвигается на ΔM_j = κ·Δε_j, масса |λ_j| = 0.240·κ·|Δε_j|; ждём отношение групп 2.
    Вклад тройки в энергию моря −½Σ|λ| линеен по |Δε| (излом) ⇒ симметричная точка — максимум энергии фермионов по направлениям расщепления."""
import os, sys, time, itertools, numpy as np, scipy.linalg as la, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from k10_31 import thin_set
from k10b_31 import dirac, edges
from worldgen31 import gammas
T0 = time.time(); eb = 0.01; M = 11.7195; TAU = (1 + 5 ** .5) / 2
r, c, cp, I, w = thin_set(0.24); H0, G7, d = dirac(c, I, w, 1.0); Y = c[I]; n = len(I)
Pj = []
for j in range(3):
    p = Y[:, 2*j]**2 * Y[:, 2*j+1]**2; Pj.append((sp.kron(sp.diags(p - p.mean()), sp.identity(d)) @ G7).tocsr())
def Hof(eps): return (H0 - M*G7 - sum(e * P for e, P in zip(eps, Pj))).tocsr()
H = Hof([eb] * 3)
# ---------- цикл плоскостей ----------
G, _ = gammas(6); G = [np.array(g, complex) for g in G]; sig = [(a + 2) % 6 for a in range(6)]
Lin = np.vstack([np.kron(np.eye(d), G[a].T) - np.kron(G[sig[a]], np.eye(d)) for a in range(6)])   # S Γ_a − Γ_σa S = 0 (vec по строкам)
_, s, Vh = la.svd(Lin); S = Vh[-1].conj().reshape(d, d); S = S / np.sqrt(np.abs((S @ S.conj().T)[0, 0]))
key = {tuple(v): i for i, v in enumerate(I)}; mp = np.empty(n, int)
for i, v in enumerate(I):
    u = [0] * 6
    for a in range(6): u[sig[a]] = v[a]
    mp[i] = key[tuple(u)]
Cop = sp.kron(sp.csr_matrix((np.ones(n), (mp, np.arange(n))), shape=(n, n)), sp.csr_matrix(S)).tocsr()
x = np.random.default_rng(5).normal(size=n*d) + 0j
print('(1) цикл плоскостей: |CH − HC| / |H| = %.1e; S унитарна до %.1e' % (np.linalg.norm(Cop @ (H @ x) - H @ (Cop @ x)) / np.linalg.norm(H @ x), np.linalg.norm(S @ S.conj().T - np.eye(d))), flush=True)
X = np.load(os.environ.get('WARM', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'work', 'k7c6_Xe.npy')))
X0 = np.linalg.qr(X)[0]; A = X0.conj().T @ (H @ X0); A = (A + A.conj().T)/2; ev, U = la.eigh(A); o = np.argsort(np.abs(ev)); V = X0 @ U[:, o[:48]]
Q = np.linalg.qr(np.hstack([V, Cop @ V, Cop @ (Cop @ V)]))[0]
def ritz(Hm, k=24):
    A = Q.conj().T @ (Hm @ Q); A = (A + A.conj().T)/2; ev, U = la.eigh(A); o = np.argsort(np.abs(ev)); return ev[o], Q @ U[:, o]
ev, Z = ritz(H); res = np.linalg.norm(H @ Z[:, :24] - Z[:, :24] * ev[:24], axis=0)
print('(1) тройка в симметризованном подпространстве (%d векторов): |λ| от %.3e до %.3e — разброс %.1e; невязка %.1e; следующая %.2e' % (Q.shape[1], np.abs(ev[:24]).min(), np.abs(ev[:24]).max(), np.abs(ev[:24]).max() - np.abs(ev[:24]).min(), res.max(), abs(ev[24])), flush=True)
# виды и их профили
E = edges(c, I); hops = []
for ax in range(6):
    R = []; Cc = []
    for i, j, a_, h in E:
        if a_ == ax: R += [i, j]; Cc += [j, i]
    hops.append(sp.kron(sp.csr_matrix((np.ones(len(R)), (R, Cc)), shape=(n, n)), sp.identity(d)).tocsr())
Vt = Z[:, :24]; B = [Vt.conj().T @ ((hops[2*j] + hops[2*j+1]) @ Vt) for j in range(3)]; B = [(b + b.conj().T)/2 for b in B]
_, W = la.eigh(sum((j + 1.3) * b for j, b in enumerate(B))); Zs = Vt @ W
lab = np.array([int(np.argmin([np.real(W[:, k].conj() @ B[j] @ W[:, k]) for j in range(3)])) for k in range(24)])
dens = np.array([sum((np.abs(Zs[:, k])**2).reshape(n, d).sum(1) for k in range(24) if lab[k] == j) for j in range(3)]); dens /= dens.sum(1, keepdims=True)
dc = max(np.abs(dens[(j + 1) % 3][mp] - dens[j]).max() for j in range(3))
print('(1) мод на вид %s; профиль вида j после цикла плоскостей совпадает с профилем вида j+1 до %.1e (наибольшая плотность %.1e)' % (np.bincount(lab, minlength=3).tolist(), dc, dens.max()), flush=True)
# классы F₄ координат
b_ = np.round((c - cp) / 5 ** .5).astype(int); a_ = np.round(c - b_ * TAU).astype(int); cls = (a_ % 2) * 2 + (b_ % 2)          # (a mod 2, b mod 2): 0 = 0, остальные — 1, τ, τ²
assert np.allclose(a_ + b_ * TAU, c)
cl = cls[I]
for j in range(3):
    h = np.zeros((4, 4))
    for k in range(3):
        np.add.at(h, (cl[:, 2*k], cl[:, 2*k+1]), dens[j] * (1 if k == j else 0))
    hs = ' '.join('%.3f' % x for x in h.ravel() if x > 1e-9)
    print('(1) вид %d: вес по парам классов F₄ (своя плоскость): %s' % (j, hs), flush=True)
print('    классы F₄ значений оси: %s' % dict(zip(np.round(c, 3).tolist(), cls.tolist())), flush=True)
# ---------- (2) неравное спаривание ----------
out = []
for dl in (0.00025, 0.0005, 0.001):
    s_ = np.array([1.0, 1.0, -2.0]); eps = eb + dl * s_; evd, Zd = ritz(Hof(eps))
    lam = np.sort(np.abs(evd[:24])); g1, g2 = lam[:16].mean(), lam[16:24].mean(); kap = g1 / (0.240 * dl)
    out.append((dl, g2 / g1, kap))
    print('(2) δ = %.5f, ε = (%.5f, %.5f, %.5f): 16 мод |λ| = %.3e, 8 мод |λ| = %.3e; отношение %.3f (ждём 2); κ = %.2f' % (dl, *eps, g1, g2, g2 / g1, kap), flush=True)
kap = out[0][2]; A1 = 0.5 * 8 * 0.240 * kap
print('(2) энергия моря от тройки: ΔE = −½Σ|λ| = −%.2f·Σ_j |Δε_j| — излом в симметричной точке; при цене конденсата c·Σ Δε_j² выгоднее всего Δε ∝ (1, 1, −2): массы 1 : 1 : 2' % A1, flush=True)
print('К7з-итог. разброс |λ| тройки %.1e (решётка поколения не различает); профили совпадают до %.1e; неравное спаривание: отношение масс групп %.3f, κ = %.2f, излом энергии %.2f   %.0f с'
      % (np.abs(ev[:24]).max() - np.abs(ev[:24]).min(), dc, out[0][1], kap, A1, time.time() - T0))

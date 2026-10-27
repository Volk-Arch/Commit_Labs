"""Ступень 3г (а, в) (журнал `track31-doc` §176): нелинейная энергия моря для профиля Хиггса — точно, без разложения.
Дираковский Хиггс ≅ скалярный потенциал для удвоенного моря (§174): E(φ) = E(H + φ) + E(H − φ) − 2E(H), E = −½Σ|λ|. Для профилей, симметричных к поворотам, H ± φ блочен по секторам
(в базисе сектора φ — диагональ: каждый базисный вектор живёт на одной орбите) ⇒ точный спектр за секунды.
(а) Смесь двух почти равных главных мод §174: f₁ («пара в противофазе», нечётная по S₂) и f₂ («пара поровну», чётная): φ = A(cos θ·f₁ + sin θ·f₂), Σφ² = A². Если при конечной амплитуде A выгоден
     угол θ ≠ 0°, 90°, пара раскалывается: юкавы (первый порядок, тождество §172) y = A(cos θ·y¹ + sin θ·y²).
(в) Ровный Хиггс φ = A/√n: точно E = −Σ max(|λ|, |φ|) + Σ|λ| — плоский, пока |φ| < min|λ|. Сравнение с профилями стены при той же норме."""
import os, sys, math, time, numpy as np, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
exec(open(os.path.join(_D, 'vac3_31.py'), encoding='utf-8').read().split("E0, m0 = evalE")[0])
rho, Mo = float(os.environ.get('RHO', '0.2')), float(os.environ.get('MO', '11.466'))
eps = 0.01 + rho * np.array([1, 1, -2]) / math.sqrt(6)
orb_of = np.empty(n, int)
for o, orb in enumerate(orbits): orb_of[np.array(orb)] = o
osz = np.array([len(o) for o in orbits]); Dh = 1 / np.sqrt(osz)
z = np.load(os.path.join(_D, '..', '..', 'work', 'ovhpi_r%g_M%g.npz' % (rho, Mo))); Pi = z['Pi']; Rg = [z['r0'], z['r1'], z['r2']]
lam, V = la.eigh(Dh[:, None] * Pi * Dh[None, :]); o_ = np.argsort(-lam)
F = []
for r in range(2):
    f = (Dh * V[:, o_[r]])[orb_of]; f /= np.linalg.norm(f); F.append(f)
y1 = np.array([F[0] @ g for g in Rg]); y2 = np.array([F[1] @ g for g in Rg])
print('моды §174: λ = %.4f / %.4f; юкавы (на единицу A) f₁ %s, f₂ %s' % (lam[o_[0]], lam[o_[1]], ' '.join('%+.2e' % v for v in y1), ' '.join('%+.2e' % v for v in y2)), flush=True)
HS = {}; colorb = {}
for kk, (h0, gg, _) in blk.items():
    Hs = h0 - Mo * gg - sum(e_ * Pb for e_, Pb in zip(eps, blkP[kk])); HS[kk] = (Hs + Hs.conj().T) / 2
    Bc = Bs[kk].tocsc(); colorb[kk] = np.array([orb_of[Bc.indices[Bc.indptr[q]] // d] for q in range(Bc.shape[1])])
del blk, blkP
E0 = sum(-0.5 * np.abs(la.eigvalsh(H_)).sum() for H_ in HS.values()); gap = min(np.abs(la.eigvalsh(H_)).min() for H_ in HS.values())
print('E(0) = %.4f; наименьшая щель моря min|λ| = %.4e   %.0f с' % (E0, gap, time.time() - T0), flush=True)
def energy(phi):
    fo = np.zeros(len(orbits))
    for o, orb in enumerate(orbits): fo[o] = phi[orb[0]]
    E = 0.0
    for kk, H_ in HS.items():
        dg = fo[colorb[kk]]
        E += -0.5 * (np.abs(la.eigvalsh(H_ + np.diag(dg))).sum() + np.abs(la.eigvalsh(H_ - np.diag(dg))).sum())
    return E - 2 * E0
const = np.ones(n) / math.sqrt(n)
for A in [float(x) for x in os.environ.get('AS', '0.5,2,8,32').split(',')]:
    row = []
    for th in range(0, 181, 30):
        t = math.radians(th); phi = A * (math.cos(t) * F[0] + math.sin(t) * F[1]); E = energy(phi)
        yy = A * (math.cos(t) * y1 + math.sin(t) * y2); row.append((th, E, yy))
    Ec = energy(A * const); best = min(row, key=lambda r: r[1])
    print('A = %-5g ровный: ΔE = %.5f (φ = %.2e на метку) | смесь f₁/f₂ по θ: %s | лучший θ = %d°: юкавы %s (отношение в паре %.3f)'
          % (A, Ec, A / math.sqrt(n), '  '.join('%d°:%.5f' % (r[0], r[1]) for r in row), best[0], ' '.join('%.2e' % abs(v) for v in best[2]),
             min(abs(best[2][0]), abs(best[2][1])) / max(abs(best[2][0]), abs(best[2][1]), 1e-30)), flush=True)
print('3г(а,в): готово   %.0f с' % (time.time() - T0))

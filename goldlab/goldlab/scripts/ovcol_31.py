"""Цветовая разметка нулей перекрытия (журнал `track31-doc` §170): спиновые генераторы плоскостей S_j = (i/2)Γ_{2j}Γ_{2j+1} (только спинорный индекс — это картановы генераторы SU(4)
цвета-лептона, калибровочные по §112) на нулевом пространстве каждого вида и киральности. Если нули — собственные состояния с весами (±½, ±½, ±½), цвет размечается: у Γ₇ = +1 (4 SU(4))
веса с чётным числом минусов — лептон (+ + +) (|ΣS| = 3/2) и три кварка; у Γ₇ = −1 (4̄) — противоположные."""
import os, sys, math, time, numpy as np, scipy.linalg as la, scipy.sparse as sp
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
exec(open(os.path.join(_D, 'vac3_31.py'), encoding='utf-8').read().split("E0, m0 = evalE")[0])
Gm = [np.array(g, complex) for g in G]; Sj = [0.5j * Gm[2*j] @ Gm[2*j+1] for j in range(3)]
def spec_j(kk):
    s_ = [j for j in range(3) if kk[j] in (3, 5)]; return s_[0] if len(s_) == 1 else -1
for rho, Mo in [tuple(float(v) for v in x.split(':')) for x in os.environ.get('PTS', '0.2:11.466').split(',')]:
    eps = 0.01 + rho * np.array([1, 1, -2]) / math.sqrt(6); Z = {}
    for kk, (h0, gg, _) in blk.items():
        Hs = h0 - Mo * gg - sum(e_ * Pb for e_, Pb in zip(eps, blkP[kk])); Hs = (Hs + Hs.conj().T) / 2
        e, U = la.eigh(Hs); _, sv, Wh = la.svd(np.eye(len(e)) + gg @ ((U * np.sign(e)) @ U.conj().T)); z = Wh[sv < 1e-9].conj().T
        if z.shape[1] == 0: continue
        c7, R = la.eigh(z.conj().T @ gg @ z); z = z @ R; V = (Bs[kk] @ z).reshape(n, d, -1)
        for s_, sel in (('L', c7 > 0), ('R', c7 < 0)):
            for i in np.where(sel)[0]: Z.setdefault((spec_j(kk), s_), []).append((kk, V[:, :, i]))
    print('ρ = %.2f, M = %.3f:' % (rho, Mo), flush=True)
    for key in sorted(Z):
        vs = Z[key]; m = len(vs); Smat = []
        for S in Sj:
            A = np.array([[np.einsum('lx,xy,ly->', vs[a][1].conj(), S, vs[b][1]) for b in range(m)] for a in range(m)]); Smat.append(A)
        # общие собственные векторы (коммутируют): диагонализуем случайную комбинацию
        Cm = sum(np.random.default_rng(1).normal() * A for A in Smat); w, Q = la.eigh(0.5 * (Cm + Cm.conj().T))
        wts = [tuple(np.round(np.real(np.diag(Q.conj().T @ A @ Q)), 3)) for A in Smat]; wts = list(zip(*wts))
        spread = max(np.abs(Q.conj().T @ A @ Q - np.diag(np.diag(Q.conj().T @ A @ Q))).max() for A in Smat)
        print('  вид %s, %s (нулей %d, секторы %s): веса (S₀, S₁, S₂) = %s; недиагональность %.1e'
              % (key[0], key[1], m, ' '.join(''.join(map(str, v[0])) for v in vs), ' '.join('(%+.2f %+.2f %+.2f)' % w_ for w_ in wts), spread), flush=True)
print('итог. готово   %.0f с' % (time.time() - T0))

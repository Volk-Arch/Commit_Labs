"""Д1.в(а) на шести осях (журнал `track31-doc` §194): число семейств оператора из порядка (счётная координата, синк) при сдвиге окна тонкой тени (фазон) — 0 / 1 / 3 или 1 / 5?
Сдвиг ломает повороты плоскостей ⇒ без секторов; вещественное представление: γ_a — шесть вещественных антисимметричных антикоммутирующих 8×8 (γ² = −1, Cl(0, 6) = M₈(R)), H = Σ_a D_a ⊗ γ_a —
вещественная симметричная (то же, что Σ (iD_a) ⊗ Γ_a); нули — сдвиг-обращение около 0. Окно Σ(y′ − s·u)² < R², u — направление сдвига (DIR: diag — (1,…,1)/…, axis — (1,0,…))."""
import os, sys, math, time, itertools, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
from k10_31 import thin_set_r, r_of_rho
T0 = time.time(); TAU = (1 + 5 ** 0.5) / 2; K = 6; R0 = r_of_rho(0.24)
X = np.array([[0, 1], [1, 0.]]); Zp = np.array([[1, 0], [0, -1.]]); E = np.array([[0, 1], [-1, 0.]]); I2 = np.eye(2); P = {'1': I2, 'X': X, 'Z': Zp, 'E': E}
gam = [np.kron(np.kron(P[t[0]], P[t[1]]), P[t[2]]) for t in ['11E', '1EX', 'XEZ', 'ZEZ', 'E1Z', 'EXX']]
g7 = np.eye(8)
for g in gam: g7 = g7 @ g
print('проверка γ: {γ_a, γ_b} = −2δ — %.1e; Γ₇ = Πγ: Γ₇² − 1 = %.1e, симм. %.1e, {Γ₇, γ_a} %.1e' % (max(np.abs(gam[a] @ gam[b] + gam[b] @ gam[a] + 2 * (a == b) * np.eye(8)).max() for a in range(6) for b in range(6)),
      np.abs(g7 @ g7 - np.eye(8)).max(), np.abs(g7 - g7.T).max(), max(np.abs(g7 @ g + g @ g7).max() for g in gam)), flush=True)
_, c, cp, I0, _w = thin_set_r(R0, k=K, rax=R0); m_ = len(c)
Iall = np.indices((m_,) * K).reshape(K, -1).T
for DIR in os.environ.get('DIRS', 'diag').split(','):
    u = np.ones(K) / 1.0 if DIR == 'diag' else np.eye(K)[0]
    for s in [float(x) for x in os.environ.get('SS', '0,0.4,0.5,0.618').split(',')]:
        RB = float(os.environ.get('RB', R0)); Q = ((cp[Iall] - s * u) ** 2).sum(1); I = Iall[Q < RB * RB]; n = len(I); key = {tuple(v): i for i, v in enumerate(I)}
        Ds = []; odd = 0; tot = 0
        for a in range(K):
            rows, cols, vals = [], [], []; seen = set()
            for i, v in enumerate(I):
                if i in seen: continue
                ch = [key[tuple(list(v[:a]) + [q] + list(v[a + 1:]))] for q in range(m_) if tuple(list(v[:a]) + [q] + list(v[a + 1:])) in key]
                ch = sorted(ch, key=lambda q: c[I[q][a]]); seen.update(ch); odd += len(ch) * (len(ch) % 2); tot += len(ch)
                for x_, p in enumerate(ch):
                    for z_, q in enumerate(ch):
                        if x_ != z_: rows.append(p); cols.append(q); vals.append((-1) ** (x_ - z_) / (x_ - z_))
            Ds.append(sp.csr_matrix((vals, (rows, cols)), shape=(n, n)))
        H = sum(sp.kron(Ds[a], sp.csr_matrix(gam[a])) for a in range(K)).tocsc(); H = (H + H.T) / 2
        k_ = int(os.environ.get('NEV', '40'))
        try:
            if n * 8 <= 12000: e = la.eigvalsh(H.toarray())
            else: e, U = sla.eigsh(H, k=k_, sigma=1e-5, which='LM')
        except Exception as ex:
            print('   s = %.3f: ошибка %s' % (s, ex), flush=True); continue
        ae = np.sort(np.abs(e)); nz = int((ae < 1e-6).sum())
        print('[%s] s = %.3f: меток %d, доля меток на нечётных нитях %.3f; нулей %d (семейств %.2f); следующие |λ| %s   %.0f с'
              % (DIR, s, n, odd / tot, nz, nz / 8, ' '.join('%.3f' % x for x in ae[nz:nz + 6]), time.time() - T0), flush=True)
print('шесть осей, сдвиг: готово   %.0f с' % (time.time() - T0))

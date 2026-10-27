"""Ступень 3д-1 (журнал `track31-doc` §177): обратная связь «Хиггс → вакуум» — раскалывает ли пару ломка S₂ самого вакуума.
Вакуум ε = 0.01 + ρ(1,1,−2)/√6 + δ(1,−1,0)/√2 (δ — ломка S₂ пары). Для каждого δ: окно (нули видов), энергия моря E(ε), отклик Π (§174, 193 орбиты, точно), две главные моды и их юкавы (тождество §172),
точный нелинейный выигрыш главной моды при A = 8 (§176). Вопросы: (1) растёт ли выигрыш Хиггса с |δ| (Хиггс подталкивает ломку S₂) и насколько по сравнению с ценой ломки для моря;
(2) как раскалывается пара на единицу δ и что получает одиночная.
Плюс геометрия: какие метки — «стена» (W ≈ 12.9), где сидит Хиггс; значения их координат."""
import os, sys, math, time, numpy as np, scipy.linalg as la
from collections import Counter
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
exec(open(os.path.join(_D, 'vac3_31.py'), encoding='utf-8').read().split("E0, m0 = evalE")[0])
g7 = G7[:d, :d].toarray(); Hc = H0.tocsr()
Wl = np.array([np.real(np.trace(g7 @ Hc[i*d:(i+1)*d, i*d:(i+1)*d].toarray())) / d for i in range(n)]); Wr = np.round(Wl, 2)
# геометрия: типы меток по значениям координат
def vtype(v):
    a = sorted(np.round(np.abs(v), 3)); return ' '.join('%g' % x for x in a)
tau = (1 + 5 ** 0.5) / 2
print('значения тонкой координаты: %s' % np.round(sorted(set(np.round(np.abs(Y).ravel(), 4))), 4), flush=True)
for wv in sorted(set(Wr))[:12]:
    sel = np.where(Wr == wv)[0]; cnt = Counter(vtype(Y[i]) for i in sel)
    print('  W = %6.2f (%4d меток): |координаты| — %s' % (wv, len(sel), '; '.join('%s ×%d' % kv for kv in cnt.most_common(3))), flush=True)
orb_of = np.empty(n, int)
for o, orb in enumerate(orbits): orb_of[np.array(orb)] = o
no = len(orbits); osz = np.array([len(o) for o in orbits]); Dh = 1 / np.sqrt(osz)
colorb = {}
for kk, B in Bs.items():
    Bc = B.tocsc(); colorb[kk] = np.array([orb_of[Bc.indices[Bc.indptr[q]] // d] for q in range(B.shape[1])])
def spec_j(kk):
    s_ = [j for j in range(3) if kk[j] in (3, 5)]; return s_[0] if len(s_) == 1 else -1
rho = float(os.environ.get('RHO', '0.2')); Mo = float(os.environ.get('MO', '11.466'))
first = None
for dl in [float(x) for x in os.environ.get('DELS', '0,0.005,0.01,0.02,0.04').split(',')]:
    eps = 0.01 + rho * np.array([1, 1, -2]) / math.sqrt(6) + dl * np.array([1, -1, 0]) / math.sqrt(2)
    Pi = np.zeros((no, no)); rho_g = {0: np.zeros(n), 1: np.zeros(n), 2: np.zeros(n)}; Es = 0.0; HS = {}; nz = Counter()
    for kk, (h0, gg, _) in blk.items():
        Hs = h0 - Mo * gg - sum(e_ * Pb for e_, Pb in zip(eps, blkP[kk])); Hs = (Hs + Hs.conj().T) / 2; HS[kk] = Hs
        e, Uq = la.eigh(Hs); Es += -0.5 * np.abs(e).sum()
        neg = e < 0; pos = ~neg; Wm = 2.0 / (np.abs(e[neg])[:, None] + np.abs(e[pos])[None, :])
        co = colorb[kk]; os_ = np.unique(co); Yr = np.empty((len(os_), Wm.size), complex)
        for t, o in enumerate(os_):
            c_ = co == o; X = Uq[c_][:, neg].conj().T @ Uq[c_][:, pos]; Yr[t] = (np.sqrt(Wm) * X).ravel()
        Pi[np.ix_(os_, os_)] += np.real(Yr @ Yr.conj().T)
        _, sv, Wh = la.svd(np.eye(len(e)) + gg @ ((Uq * np.sign(e)) @ Uq.conj().T)); z = Wh[sv < 1e-9].conj().T
        if z.shape[1]:
            c7, Rr = la.eigh(z.conj().T @ gg @ z); z = z @ Rr
            for i in range(z.shape[1]):
                nz[spec_j(kk)] += 1
                if c7[i] > 0 and spec_j(kk) >= 0: rho_g[spec_j(kk)] += (np.abs((Bs[kk] @ z[:, i]).reshape(n, d)) ** 2).sum(1) / 4
    lam, V = la.eigh(Dh[:, None] * Pi * Dh[None, :]); o_ = np.argsort(-lam)
    modes = []
    for r in range(2):
        f = (Dh * V[:, o_[r]])[orb_of]; f /= np.linalg.norm(f); y = np.array([f @ rho_g[g] for g in range(3)]) * math.sqrt(n); modes.append((lam[o_[r]], f, y))
    # точный нелинейный выигрыш главной моды при A = 8
    A = 8.0; fo = np.array([modes[0][1][orb[0]] for orb in orbits]) * A; dE = 0.0
    for kk, Hs in HS.items():
        dg = fo[colorb[kk]]; dE += -0.5 * (np.abs(la.eigvalsh(Hs + np.diag(dg))).sum() + np.abs(la.eigvalsh(Hs - np.diag(dg))).sum()) + np.abs(la.eigvalsh(Hs)).sum()
    if first is None: first = (Es, dE)
    print('δ = %.3f: нулей по видам %s; ΔE моря %+.4f; ΔE Хиггса (A = 8) %.4f (сдвиг %+.4f); главные числа %.4f / %.4f; юкавы мода 1 %s | мода 2 %s; отношение в паре (мода 1) %.4f   %.0f с'
          % (dl, dict(sorted(nz.items())), Es - first[0], dE, dE - first[1], modes[0][0], modes[1][0], ' '.join('%+.4f' % v for v in modes[0][2]), ' '.join('%+.4f' % v for v in modes[1][2]),
             min(abs(modes[0][2][0]), abs(modes[0][2][1])) / max(abs(modes[0][2][0]), abs(modes[0][2][1])), time.time() - T0), flush=True)
print('3д-1: готово   %.0f с' % (time.time() - T0))

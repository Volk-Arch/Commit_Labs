"""К7м-3 (vac3t_31; env FIELD = tilt | g | y1 — §164: g — постоянная компонента калибровочного поля вдоль тонкой оси, механизм Хосотани): восприимчивость моря к «наклону» t·y·Γ₇ (заряд ±2, роль Хиггса, §152) по плоскостям на фоне «2 + 1» — в какую плоскость сядет Хиггс (журнал `track31-doc` §153). Основа — К7м-2: ломается ли оставшаяся S₂? На фоне выбранного вакуумом спаривания ε = 0.01 + ρ·(1,1,−2)/√6 (S₃ → S₂, §150) включаем второе цветобезопасное поле — нечётное в своей
плоскости Q_j = y_{2j}y_{2j+1}·Γ₇ (§139) — по разным направлениям g = γ·u: какое направление выгоднее морю. Если выгоднее направление с частью (1,−1,0) (нечётное по S₂), три поколения
различаются все (журнал `track31-doc` §150). Поле Q_j ломает поворот R_j до R_j² — сектора с k_j и k_j + 4 сливаются."""
import os, sys, math, time, numpy as np, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
src = open(os.path.join(_D, 'vac3_31.py'), encoding='utf-8').read().split("E0, m0 = evalE")[0]
exec(src)
blkQ = {}
import scipy.sparse as sp
_FT = os.environ.get('FIELD', 'tilt')
if _FT == 'g':  Fv = [sp.kron(sp.identity(n), sp.csr_matrix(np.array(G[2 * j], complex))).tocsr() for j in range(3)]          # калибровочное поле вдоль оси 2j (Хосотани)
elif _FT == 'y1': Fv = [sp.kron(sp.diags(Y[:, 2 * j]), sp.identity(d)).tocsr() for j in range(3)]
else: Fv = [(sp.kron(sp.diags(Y[:, 2 * j]), sp.identity(d)) @ G7).tocsr() for j in range(3)]
def Qb(k1, k2, j):
    if (k1, k2, j) not in blkQ: blkQ[(k1, k2, j)] = (Bs[k1].conj().T @ (Fv[j] @ Bs[k2])).toarray()
    return blkQ[(k1, k2, j)]
def energy(eps, g):
    act = [j for j in range(3) if abs(g[j]) > 0]; groups = {}
    for kk in blk:
        rep = tuple((kk[j] % 2) if j in act else kk[j] for j in range(3)); groups.setdefault(rep, []).append(kk)
    E = 0.0; low = {0: 1e9, 1: 1e9, 2: 1e9}
    for rep, mem in groups.items():
        dims = [Bs[kk].shape[1] for kk in mem]; off = np.concatenate([[0], np.cumsum(dims)]); D_ = off[-1]; Hm = np.zeros((D_, D_), complex)
        for a, ka in enumerate(mem):
            h0, g7, _ = blk[ka]; Hm[off[a]:off[a+1], off[a]:off[a+1]] = h0 - Mw * g7 - sum(e_ * Pb for e_, Pb in zip(eps, blkP[ka]))
            for b, kb in enumerate(mem):
                for j in act:
                    if all(kb[q] == ka[q] for q in range(3) if q != j) and (kb[j] - ka[j]) % 8 in (2, 6): Hm[off[a]:off[a+1], off[b]:off[b+1]] -= g[j] * Qb(ka, kb, j)
        if len(mem) > 4 or True:                                                                # память: большие слитые сектора — только собственные числа
            e = la.eigvalsh((Hm + Hm.conj().T) / 2, overwrite_a=True); E += -0.5 * np.abs(e).sum(); del Hm; continue
        e, U = la.eigh((Hm + Hm.conj().T) / 2); E += -0.5 * np.abs(e).sum()
        # массы видов: низшие |λ| с весом сектора вида (по составу собственного вектора)
        sw = np.zeros((3, len(e)))
        for a, ka in enumerate(mem):
            s_ = [j for j in range(3) if ka[j] in (3, 5)]
            if len(s_) == 1: sw[s_[0]] += (np.abs(U[off[a]:off[a+1], :]) ** 2).sum(0)
        for j in range(3):
            sel = sw[j] > 0.5
            if sel.any(): low[j] = min(low[j], np.abs(e[sel]).min())
    blkQ.clear()
    return E, [low[0], low[1], low[2]]
rho = float(os.environ.get('RHO', '0.2')); u1 = np.array([1, 1, -2]) / math.sqrt(6); eps = 0.01 + rho * u1
E0, m0 = energy(eps, np.zeros(3)); print('фон: ε = (%.4f, %.4f, %.4f); массы видов %s   %.0f с' % (*eps, ' '.join('%.2e' % x for x in m0), time.time() - T0), flush=True)
dirs = {'(1,−1,0)': (1, -1, 0), '(1,0,0)': (1, 0, 0), '(0,0,1)': (0, 0, 1), '(1,1,−2)': (1, 1, -2), '(1,1,1)': (1, 1, 1)}
if os.environ.get('DIRS'):                                                               # напр. DIRS="1,0,0;1,1,0" — проверка S₂ за квадратичным порядком
    dirs = {'(%s)' % d_: tuple(float(x) for x in d_.split(',')) for d_ in os.environ['DIRS'].split(';')}
res = []
for gm in [float(x) for x in os.environ.get('GMS', '0.02').split(',')]:
    for nm, u in dirs.items():
        u = np.array(u, float); u /= np.linalg.norm(u); E, m = energy(eps, gm * u); ms = np.sort(m); res.append((gm, nm, E - E0, m))
        print('γ = %.3f, направление %-16s: ΔE = %+.5f; массы видов %s; отношения %.1f / %.1f   %.0f с' % (gm, nm, E - E0, ' '.join('%.2e' % x for x in m), ms[1] / ms[0], ms[2] / ms[1], time.time() - T0), flush=True)
gm = max(r[0] for r in res); best = min((r for r in res if r[0] == gm), key=lambda r: r[2])
print('К7м-3-итог. ρ = %.2f, γ = %.3f: выгоднее направление %s (ΔE = %+.5f); массы видов %s' % (rho, gm, best[1], best[2], ' '.join('%.2e' % x for x in best[3])))

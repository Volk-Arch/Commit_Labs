"""Что мы мерили (журнал `track31-doc` §181): поколения — двойники? «Рябь» мод вдоль каждой из шести осей.
Для моды z и оси a: R_a = Σ_{рёбра оси a} κ|z_i − z_j|² / Σ κ(|z_i|² + |z_j|²) (κ — вес ребра, как в члене Вильсона): ≈ 0 — плавно вдоль оси (импульс 0), ≈ 2 — знак меняется на каждом шаге (импульс π, двойник).
(1) Нули перекрытия (тройка и «одно семейство») при выбранных r Вильсона (WR), M, ρ: рябь по осям по видам.
(2) Без Вильсона (WR = 0): низшие уровни голого оператора H₀ (M = 0) по секторам: сколько лёгких и как их масса зависит от числа «рябящих» осей и плоскостей — раскладывает ли золотой куб двойников сам."""
import os, sys, math, time, numpy as np, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
exec(open(os.path.join(_D, 'vac3_31.py'), encoding='utf-8').read().split("E0, m0 = evalE")[0])
from k10b_31 import edges
E = edges(c, I); ei = np.array([e_[0] for e_ in E]); ej = np.array([e_[1] for e_ in E]); ea = np.array([e_[2] for e_ in E]); eh = np.array([e_[3] for e_ in E])
kap = 0.5 * (w[ei] + w[ej]) / eh ** 2
def ripple(V):                                                                                     # V: (n, d)
    a2 = (np.abs(V) ** 2).sum(1); out = []
    for ax in range(6):
        s = ea == ax; dif = (np.abs(V[ei[s]] - V[ej[s]]) ** 2).sum(1)
        out.append((kap[s] * dif).sum() / max((kap[s] * (a2[ei[s]] + a2[ej[s]])).sum(), 1e-30))
    return np.array(out)
def spec_j(kk):
    s_ = [j for j in range(3) if kk[j] in (3, 5)]; return s_[0] if len(s_) == 1 else -1
WR = float(os.environ.get('WR', '1.0'))
rho = float(os.environ.get('RHO', '0')); eps = 0.01 + rho * np.array([1, 1, -2]) / math.sqrt(6)
if WR > 0:
    for Mo in [float(x) for x in os.environ.get('MS', '8.43,12.555').split(',')]:
        acc = {}
        for kk, (h0, gg, _) in blk.items():
            Hs = h0 - Mo * gg - sum(e_ * Pb for e_, Pb in zip(eps, blkP[kk])); Hs = (Hs + Hs.conj().T) / 2
            e, Uq = la.eigh(Hs); _, sv, Wh = la.svd(np.eye(len(e)) + gg @ ((Uq * np.sign(e)) @ Uq.conj().T)); z = Wh[sv < 1e-9].conj().T
            for i in range(z.shape[1]): acc.setdefault(spec_j(kk), []).append(ripple((Bs[kk] @ z[:, i]).reshape(n, d)))
        print('WR = %g, ρ = %.2f, M = %.3f: рябь R по осям 0..5 (≈0 плавно, ≈2 — импульс π):' % (WR, rho, Mo), flush=True)
        for j in sorted(acc):
            Rm = np.mean(acc[j], 0); print('   %s (нулей %d): %s' % ('поколение %d' % j if j >= 0 else 'одно семейство/прочие', len(acc[j]), ' '.join('%.2f' % x for x in Rm)), flush=True)
else:
    # голый оператор: низшие уровни по секторам, их рябь — число «рябящих» осей и плоскостей
    rows = []
    for kk, (h0, gg, _) in blk.items():
        Hs = h0 - sum(e_ * Pb for e_, Pb in zip(eps, blkP[kk])); Hs = (Hs + Hs.conj().T) / 2
        e, Uq = la.eigh(Hs); o = np.argsort(np.abs(e))[:int(os.environ.get('KL', '6'))]
        for i in o:
            R = ripple((Bs[kk] @ Uq[:, i]).reshape(n, d)); ax = R > 1.0; pl = [bool(ax[2*j] or ax[2*j+1]) for j in range(3)]
            rows.append((abs(e[i]), int(ax.sum()), int(sum(pl)), ''.join('π' if x else '0' for x in ax)))
    rows.sort(); lam = np.array([r_[0] for r_ in rows])
    print('голый оператор (без Вильсона), ρ = %.2f: всего уровней %d; |λ| < 0.05: %d, < 0.1: %d, < 0.3: %d' % (rho, len(rows), (lam < 0.05).sum(), (lam < 0.1).sum(), (lam < 0.3).sum()), flush=True)
    from collections import defaultdict
    by = defaultdict(list)
    for r_ in rows: by[r_[1]].append(r_[0])
    print('  по числу «рябящих» осей: %s' % '; '.join('%d осей: %d уровней, |λ| мин %.3f медиана %.3f' % (k, len(v), min(v), np.median(v)) for k, v in sorted(by.items())), flush=True)
    byp = defaultdict(list)
    for r_ in rows: byp[r_[2]].append(r_[0])
    print('  по числу «рябящих» плоскостей: %s' % '; '.join('%d пл.: %d уровней, |λ| мин %.3f медиана %.3f' % (k, len(v), min(v), np.median(v)) for k, v in sorted(byp.items())), flush=True)
    print('  20 самых лёгких: %s' % '  '.join('%.3f[%s]' % (r_[0], r_[3]) for r_ in rows[:20]), flush=True)
print('рябь: готово   %.0f с' % (time.time() - T0))

"""Н3′: какое поле рождает само взаимодействие — разложение пары нулей «левый × правый» (конденсат) по типам спинорных полей (журнал `track31-doc` §166).
Конденсат канала (i, j): F_ij(ℓ) = Σ_{a ∈ L_i, b ∈ R_j} z_a(ℓ)·z_b(ℓ)† — локальная матрица d×d на каждой метке (L — нули с Γ₇ = +1, R — с −1). Он переводит R → L, значит, антикоммутирует
с Γ₇ ⇒ только нечётные степени Клиффорда: вектор Γ_a (6), 3-форма Γ_aΓ_bΓ_c (20), 5-форма (6). Разложение: доли веса Σ_ℓ |tr(Γ_A† F(ℓ))|²/d по типам и по плоскостям индексов —
вектор в плоскости p; 3-форма «по оси из каждой плоскости» (тип Ω = dz₁∧dz₂∧dz₃, 8 штук) или «две оси одной плоскости + одна другой» (12 штук); 5-форма. Точки: ρ = 0.2, M = 11.466
(«ровно тройка») и ρ = 0, M = 12."""
import os, sys, math, time, itertools, numpy as np, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
exec(open(os.path.join(_D, 'vac3_31.py'), encoding='utf-8').read().split("E0, m0 = evalE")[0])
Gm = [np.array(g, complex) for g in G]; g7 = G7[:d, :d].toarray()
basis = []                                                                                         # нечётные элементы Клиффорда
for k in (1, 3, 5):
    for idx in itertools.combinations(range(6), k):
        M_ = np.eye(d, dtype=complex)
        for a in idx: M_ = M_ @ Gm[a]
        basis.append((idx, M_))
def kind(idx):
    pl = [a // 2 for a in idx]
    if len(idx) == 1: return 'вектор, плоскость %d' % pl[0]
    if len(idx) == 3: return '3-форма Ω-типа (ось из каждой плоскости)' if sorted(pl) == [0, 1, 2] else '3-форма: плоскость %d целиком + ось плоскости %d' % (max(set(pl), key=pl.count), [p for p in pl if pl.count(p) == 1][0])
    return '5-форма'
def spec_j(kk):
    s_ = [j for j in range(3) if kk[j] in (3, 5)]; return s_[0] if len(s_) == 1 else -1
for rho, Mo in [tuple(float(v) for v in x.split(':')) for x in os.environ.get('PTS', '0.2:11.466,0:12.0').split(',')]:
    eps = 0.01 + rho * np.array([1, 1, -2]) / math.sqrt(6); Z = {}
    for kk, (h0, gg, _) in blk.items():
        Hs = h0 - Mo * gg - sum(e_ * Pb for e_, Pb in zip(eps, blkP[kk])); Hs = (Hs + Hs.conj().T) / 2
        e, U = la.eigh(Hs); _, sv, Wh = la.svd(np.eye(len(e)) + gg @ ((U * np.sign(e)) @ U.conj().T)); z = Wh[sv < 1e-9].conj().T
        if z.shape[1] == 0: continue
        c7, R = la.eigh(z.conj().T @ gg @ z); z = z @ R; V = (Bs[kk] @ z).reshape(n, d, -1); j = spec_j(kk)
        for s_, sel in (('L', c7 > 0), ('R', c7 < 0)):
            if sel.any(): Z.setdefault((j, s_), []).append(V[:, :, sel])
    Z = {k: np.concatenate(v, 2) for k, v in Z.items()}; fams = sorted(set(k[0] for k in Z))
    print('\nρ = %.2f, M = %.3f: семьи %s' % (rho, Mo, fams), flush=True)
    for i in fams:
        for j in fams:
            if (i, 'L') not in Z or (j, 'R') not in Z: continue
            # сумма по парам мод (a, b) с одинаковым индексом цвета/спина невозможна без привязки — берём полный блок: F_ab(ℓ) = z_a z_b†, вес — сумма по всем a, b
            Fab = np.einsum('lxa,lyb->labxy', Z[(i, 'L')], Z[(j, 'R')].conj())
            w = {}; tot = 0.0
            for idx, B in basis:
                c_ = np.einsum('yx,labxy->lab', B.conj(), Fab) / d; val = float((np.abs(c_) ** 2).sum()); tot += val
                w[kind(idx)] = w.get(kind(idx), 0) + val
            full = float((np.abs(Fab) ** 2).sum()) / d
            print('  канал L(%s) × R(%s): нечётная доля %.3f; %s' % ('вид %d' % i if i >= 0 else 'партнёр', 'вид %d' % j if j >= 0 else 'партнёр', tot / full,
                  '; '.join('%s %.3f' % (k, v / tot) for k, v in sorted(w.items(), key=lambda kv: -kv[1]) if v / tot > 0.005)), flush=True)
print('Н3′-итог. готово   %.0f с' % (time.time() - T0))

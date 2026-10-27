"""Масса как остановка, перенесённая в 10D (журнал `track31-doc` §186; мысль пользователя «масса — сопротивление проталкиванию»; dirac-doc §50, §61).
В 1+1 (§50) частица останавливается только на «глубоких» событиях (тень в круге r·τ^{−k}), m² = κ·(плотность остановок). Дираковский канал §172 — то же правило: юкава поколения
= среднее профиля φ по его (C-)плотности. Здесь φ — не отклик моря, а чисто геометрическое множество остановок по тонкой метке: (а) «глубокие» — тень тонкой метки в шаре
радиуса r_k = R·τ^{−k/2}… (скан по радиусу), (б) оболочки алфавита (ямки 0/±τ, стена — ровно одна ±1, обод — есть ±τ⁻¹). Печать: массы трёх четвёрок (сингулярные числа Y),
вес поколений в каждой — даёт ли геометрия остановок лестницу между поколениями."""
import os, sys, math, time, numpy as np, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
exec(open(os.path.join(_D, 'vac3_31.py'), encoding='utf-8').read().split("E0, m0 = evalE")[0])
Gm = [np.array(g, complex) for g in G]; g7 = G7[:d, :d].toarray()
ns = la.null_space(np.vstack([np.kron(Gm[a].conj().T, np.eye(d)) - np.kron(np.eye(d), Gm[a]) for a in range(6)]))
U = ns[:, 0].reshape(d, d, order='F'); U = U / np.sqrt(np.abs(U @ U.conj().T)[0, 0])
Hc = H0.tocsr(); Wl = np.array([np.real(np.trace(g7 @ Hc[i*d:(i+1)*d, i*d:(i+1)*d].toarray())) / d for i in range(n)]); Wr = np.round(Wl, 1)
yp = np.stack([Y[:, 2*j] ** 2 + Y[:, 2*j+1] ** 2 for j in range(3)], 1)
def spec_j(kk):
    s_ = [j for j in range(3) if kk[j] in (3, 5)]; return s_[0] if len(s_) == 1 else -1
def lepton(kk, j):                                                                                   # разметка §137/§172: спинорные знаки из зарядов сектора; лептон — все знаки одинаковы
    s = [((kk[p] - (4 if p == j else 0)) % 8) for p in range(3)]; return len(set(s)) == 1
def place(i):
    if Wr[i] == 8.3: return 'центр'
    if Wr[i] == 9.1: return 'бок %d' % int(np.argmin(yp[i]))
    return 'прочие'
for rho, Mo in [tuple(float(v) for v in x.split(':')) for x in os.environ.get('PTS', '0.2:11.466,0:12.555').split(',')]:
    eps = 0.01 + rho * np.array([1, 1, -2]) / math.sqrt(6); L = []; R = []
    for kk, (h0, gg, _) in blk.items():
        Hs = h0 - Mo * gg - sum(e_ * Pb for e_, Pb in zip(eps, blkP[kk])); Hs = (Hs + Hs.conj().T) / 2
        e, Uq = la.eigh(Hs); _, sv, Wh = la.svd(np.eye(len(e)) + gg @ ((Uq * np.sign(e)) @ Uq.conj().T)); z = Wh[sv < 1e-9].conj().T
        if z.shape[1] == 0: continue
        c7, Rr = la.eigh(z.conj().T @ gg @ z); z = z @ Rr; V = (Bs[kk] @ z).reshape(n, d, -1)
        for i in range(z.shape[1]): (L if c7[i] > 0 else R).append(dict(kk=kk, j=spec_j(kk), lep=lepton(kk, spec_j(kk)), v=V[:, :, i]))
    if not L or not R: print('\n=== ρ = %.2f, M = %.3f: нулей нет' % (rho, Mo), flush=True); continue
    A = np.stack([x['v'] for x in L], 2); B = np.stack([x['v'] for x in R], 2)                   # (n, d, 12)
    AU = np.einsum('yx,lxa->lya', U.conj(), A)                                                       # (U† вставлен: zᵀU†z' = Σ_x z_x (U†)_{xy} z'_y = Σ_y (U*ᵀ... ) — через U*)
    # проверка нормировки: φ = 1 даёт сингулярные числа 1
    Y1 = np.einsum('lya,lyb->ab', AU, B); print('\n=== ρ = %.2f, M = %.3f: φ = 1 ⇒ сингулярные числа %s' % (rho, Mo, ' '.join('%.3f' % s for s in la.svdvals(Y1))), flush=True)
    gL = np.array([x['j'] for x in L]); lepL = np.array([x['lep'] for x in L])
    TAU = (1 + 5 ** 0.5) / 2; q = (cp[I] ** 2).sum(1); ab = np.abs(Y)
    is0 = ab < 1e-6; isT = np.abs(ab - TAU) < 1e-6; is1 = np.abs(ab - 1) < 1e-6; isI = np.abs(ab - 1 / TAU) < 1e-6
    sets = [('ямки (только 0/±τ)', (is0 | isT).all(1)), ('стена (ровно одна ±1, без ±τ⁻¹)', (is1.sum(1) == 1) & (~isI.any(1))), ('обод (есть ±τ⁻¹)', isI.any(1)),
            ('две и больше ±1, без ±τ⁻¹', (is1.sum(1) >= 2) & (~isI.any(1)))]
    nT = isT.sum(1); pk = (is0 | isT).all(1); wl = (is1.sum(1) == 1) & (~isI.any(1))
    for h in range(7): sets.append(('ямки, ±τ ровно у %d осей' % h, pk & (nT == h)))
    for h in range(6): sets.append(('стена, ±τ ровно у %d осей' % h, wl & (nT == h)))
    if os.environ.get('PLANES'):
        sets = []
        for pl in range(3):
            ax = [2 * pl, 2 * pl + 1]
            sets.append(('ямки h = 5, ноль в плоскости %d' % pl, pk & (nT == 5) & is0[:, ax].any(1)))
            sets.append(('стена h = 5, ±1 в плоскости %d' % pl, wl & (nT == 5) & is1[:, ax].any(1)))
            sets.append(('стена h = 4, ±1 в плоскости %d' % pl, wl & (nT == 4) & is1[:, ax].any(1)))
            sets.append(('стена h = 4, 0 в плоскости %d' % pl, wl & (nT == 4) & is0[:, ax].any(1)))
    for k in range(0, 3 if not os.environ.get('PLANES') else 0): rk2 = q.max() * TAU ** (-k); sets.append(('глубокие: тень² < %.3f (k = %d)' % (rk2, k), q < rk2 + 1e-9))
    for nm, S in sets:
        Yp = np.einsum('l,lya,lyb->ab', S.astype(float), AU, B); u_, s_, _ = la.svd(Yp)
        gw = [[(np.abs(u_[gL == g, c_]) ** 2).sum() for g in range(3)] for c_ in range(len(s_))]
        dom = ' '.join('%d' % int(np.argmax(w_)) for w_ in gw)
        # по поколениям: сумма квадратов юкав строк поколения g (инвариант)
        pg = [np.sqrt((np.abs(Yp[gL == g]) ** 2).sum() / 4) for g in range(3)]
        print('  %-38s меток %5d: сингулярные %s | по поколениям (rms) %s | ведущее пок. %s' % (nm, S.sum(), ' '.join('%.3f' % x for x in s_), ' '.join('%.3f' % x for x in pg), dom), flush=True)
print('остановки: готово   %.0f с' % (time.time() - T0))

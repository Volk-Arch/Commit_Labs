"""Проверка «пяти копеек»: конденсат пустого состояния ν^cν^c (тот, что даёт M_R) наклоняет море между двумя компонентами бидублета (верх против низа)?
Модель: тонкое море мира (H на его метках, §192) ⊗ четыре слабых копии (биты 00, 01, 10, 11) без толстой динамики; физический спин — зритель (ε в майорановских парах),
так что приведённый BdG = [[H⊗1, Δ], [Δ†, −(H⊗1)*]] без требования антисимметрии Δ. Пары по таблице битов (§60): u_L (100|10) с u^c (110|00) ⇒ Δ_u = κ_u·(U ⊗ E_{10,00});
d_L (100|01) с d^c (110|11) и e_L с e^c ⇒ Δ_d = κ_d·(U ⊗ E_{01,11}); ν^c (000|00) с ν^c ⇒ Δ_ν = c·(M_ν ⊗ E_{00,00}), M_ν = v vᵀ, v — спинор J = +3/2 (ν^c, 4̄).
Копии {01, 11} не касаются ν^c ⇒ E(κ_d, c) = E(κ_d, 0) + E(0, c) точно; в блоке {00, 10} две пары интерферируют. Наклон T(c) = E(κ_u, c) − E(κ_u, 0) − E(0, c) ≠ 0 —
и есть несимметрия верх/низ, которую ν^cν^c вносит в море (знак: T < 0 — море предпочитает канал верха, T > 0 — низа). Печать по мирам: T(c) при κ = 0.3 и 0.1, доля от выигрыша
бидублета, щель семейства в канале верха (с ν) и низа (без ν). Запуск из goldlab: PYTHONUTF8=1 python checks/nutilt31.py   [WORLDS=1,2,3,4 KAP=0.3 CS=0.3,1,3]"""
import os, sys, time, itertools, numpy as np, scipy.linalg as la
t0 = time.time(); _H = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(_H, 'worlds_overlap31.py'), encoding='utf-8').read(); src = src[:src.index('worlds = []; ZS = []')]
g = {'__file__': os.path.join(_H, 'worlds_overlap31.py'), '__name__': 'wo'}; exec(compile(src, 'worlds_overlap31.py', 'exec'), g)
n, d, y2, edges, G6, g7 = g['n'], g['d'], g['y2'], g['edges'], g['G6'], g['g7']
def Umat(eps):
    for r in range(7):
        for S in itertools.combinations(range(6), r):
            M = np.eye(d, dtype=complex)
            for a in S: M = M @ G6[a]
            if all(np.allclose(M @ a_.conj() @ M.conj().T, eps * a_) for a_ in G6): return M
U = Umat(1); J = sum(1j * G6[2 * j] @ G6[2 * j + 1] / 2 for j in range(3)); ev, EV = la.eigh(J)
v = EV[:, np.argmax(ev)]; Mnu = np.outer(v, v)                                                 # J = +3/2 (ν^c); симметричная ранга 1
print('ν^c: J = %.3f, киральность Γ₇ = %+.3f; |U|²=%.1f, |M_ν|²=%.3f; U антисимм. %s, M_ν симм. %s' % (ev.max(), np.real(v.conj() @ g7 @ v), la.norm(U) ** 2, la.norm(Mnu) ** 2, np.allclose(U, -U.T), np.allclose(Mnu, Mnu.T)), flush=True)
KAP = float(os.environ.get('KAP', '0.3')); CS = [float(x) for x in os.environ.get('CS', '0.3,1,3').split(',')]; NAMES = {1: '13', 2: '73', 3: '85', 4: '245', 5: '365', 6: '605'}
Wu = np.array([[0, 1], [1, 0]], float); W00 = np.array([[1, 0], [0, 0]], float)                   # копии: индекс 0 = 00, 1 = 10
for wi in [int(x) for x in os.environ.get('WORLDS', '1,2,3,4').split(',')]:
    lo, hi = edges[wi], edges[wi + 1]; ls = np.where(y2 < (lo + hi) / 2)[0]; m = len(ls); H = g['thin_H'](ls).toarray(); H2 = np.kron(np.eye(2), H); N = H2.shape[0]
    e0 = la.eigvalsh(H); E0 = -0.5 * np.abs(e0).sum() * 2; yy = y2[ls]; shells = sorted(set(np.round(yy, 6)))
    fnu = (np.abs(yy - shells[-1]) < 1e-6).astype(float) if os.environ.get('NU', 'uni') == 'rim' else np.ones(m)          # профиль ν^cν^c: ровный или обод мира
    r_next = R2_ = g['R2'] * g['TAU'] ** (-2 * (wi and {1: 2, 2: 2, 3: 2, 4: 2, 5: 2, 6: 2}.get(wi, 1)))
    fbd = (yy < 0.5).astype(float) if os.environ.get('BID', 'all') == 'inner' else np.ones(m)                              # профиль бидублета: все метки или внутреннее окно (|y′|² < 0.5: центр + 12)
    print('   профили: ν^cν^c на %s (%d меток), бидублет на %s (%d меток)' % (os.environ.get('NU', 'uni'), int(fnu.sum()), os.environ.get('BID', 'all'), int(fbd.sum())), flush=True)
    Ul = np.kron(np.diag(fbd), U); Ml = np.kron(np.diag(fnu), Mnu)
    def Esea(ku, c):
        Dl = ku * np.kron(Wu, Ul) + c * np.kron(W00, Ml); Hb = np.block([[H2, Dl], [Dl.conj().T, -H2.conj()]]); ev_ = la.eigvalsh((Hb + Hb.conj().T) / 2); return -0.25 * np.abs(ev_).sum() - E0, np.abs(ev_).min()
    Eu0, gu0 = Esea(KAP, 0.0); print('мир %4s: %d меток, N_BdG = %d; выигрыш бидублета ΔE(κ=%.1f) = %.4f, щель семейства %.4f; %.0f с' % (NAMES.get(wi, wi), m, 2 * N, KAP, Eu0, gu0, time.time() - t0), flush=True)
    for c in CS:
        En, gn = Esea(0.0, c); Eun, gun = Esea(KAP, c); T = Eun - Eu0 - En
        Eu1, _ = Esea(0.1, 0.0); Eun1, _ = Esea(0.1, c); T1 = Eun1 - Eu1 - En
        print('   c = %.1f: ΔE(ν) = %.4f; наклон T = E(κ_u,c) − E(κ_u,0) − E(0,c) = %+.5f (%.2f %% от ΔE бидублета) при κ = %.1f, %+.5f (%.2f %%) при κ = 0.1; щель семейства: верх (с ν) %.4f, низ (без ν) %.4f, ν одна %.4f' % (
            c, En, T, 100 * T / abs(Eu0), KAP, T1, 100 * T1 / abs(Eu1), gun, gu0, gn), flush=True)
print('готово, %.0f с' % (time.time() - t0), flush=True)

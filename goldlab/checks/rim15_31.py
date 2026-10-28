"""Канал 15 (B − L, U·J) и канал 10 (U) на СОБСТВЕННЫХ подкристаллах τ: мир 245 меток (r_1) и мир 13 меток (r_2), плотно (BdG, Намбу, как nambu_31 / chan15_31, §225, §239).
Вопрос: предпочитает ли море каждого подкристалла для 15 свой собственный обод (внешнюю оболочку), как для всего мира (§239: обод 4101 — лидер)? Если да, то вместе с весами
семейств миров на своих ободах (0.04 / 0.91 / 0.98 — worlds_overlap31) это даёт зависимость лептон/кварк от поколения в направлении Джорджи — Ярлскога.
Печать: для каждой оболочки (типа) мира — ΔE/(a²Σf²) в каналах 10 и 15 и щель семейства; плюс юкава семейства мира от профиля: сингулярные числа z_Lᵀ(f ⊗ M)† z_R (§172, §229).
Запуск из goldlab: PYTHONUTF8=1 python checks/rim15_31.py   [A=0.3; WORLDS=4,1,2]"""
import os, sys, itertools, numpy as np, scipy.linalg as la
_H = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(_H, 'worlds_overlap31.py'), encoding='utf-8').read(); src = src[:src.index('worlds = []; ZS = []')]
g = {'__file__': os.path.join(_H, 'worlds_overlap31.py'), '__name__': 'wo'}; exec(compile(src, 'worlds_overlap31.py', 'exec'), g)
n, d, y2, R2, TAU, sh, edges, G6, Y, I, c, g7 = g['n'], g['d'], g['y2'], g['R2'], g['TAU'], g['sh'], g['edges'], g['G6'], g['Y'], g['I'], g['c'], g['g7']
ab = np.abs(Y); ntau = (np.abs(ab - TAU) < 1e-6).sum(1); n1 = (np.abs(ab - 1) < 1e-6).sum(1); ni = (np.abs(ab - 1 / TAU) < 1e-6).sum(1); n0 = (ab < 1e-6).sum(1)
def typ(l): return '%d%d%d%d' % (n0[l], ni[l], n1[l], ntau[l])
def Umat(eps):                                                                               # U Γ_a* U† = ε Γ_a — как в nambu_31
    for r in range(7):
        for S in itertools.combinations(range(6), r):
            M = np.eye(d, dtype=complex)
            for a in S: M = M @ G6[a]
            if all(np.allclose(M @ a_.conj() @ M.conj().T, eps * a_) for a_ in G6): return M
U = Umat(1); J = sum(1j * G6[2 * j] @ G6[2 * j + 1] / 2 for j in range(3)); A = float(os.environ.get('A', '0.3'))
print('U (ε = +1): %s; канал: U†|L⟩ → R? %s' % ('антисим.' if np.allclose(U, -U.T) else 'сим.', 'да' if np.linalg.norm((np.eye(d) - g7) @ U.conj().T @ (np.eye(d) + g7)) > 1e-6 else 'нет'))
for wi in [int(x) for x in os.environ.get('WORLDS', '4,1,2').split(',')]:
    lo, hi = edges[wi], edges[wi + 1]; ls = np.where(y2 < (lo + hi) / 2)[0]; m = len(ls); H = g['thin_H'](ls).toarray()
    e0, V0 = la.eigh(H); z = np.abs(e0) < 1e-8; Zl = V0[:, z]; E0 = -0.25 * (np.abs(e0).sum() * 2)                      # BdG при Δ = 0: спектр ±|e| дважды ⇒ −¼·2Σ|e|
    shells = sorted(set(np.round(y2[ls], 9))); print('мир %d: %d меток, нулей %d, щель %.3f, оболочки %s' % (wi, m, int(z.sum()), np.abs(e0[~z]).min(), ' '.join('%.3f' % s for s in shells)), flush=True)
    PL = (np.eye(d) + g7) / 2; PR = (np.eye(d) - g7) / 2
    for nm, M in (('10 (U)', U), ('15 (UJ)', U @ J)):
        for s in shells:
            f = (np.abs(y2[ls] - s) < 1e-9).astype(float); types = sorted(set(typ(int(l)) for l in ls[f > 0]))
            Dl = A * np.kron(np.diag(f), M); Hb = np.block([[H, Dl], [Dl.conj().T, -H.conj()]]); ev = la.eigvalsh((Hb + Hb.conj().T) / 2)
            E = -0.25 * np.abs(ev).sum(); gap = np.abs(ev).min()
            # юкава семейства мира от профиля f: z_L^T (f ⊗ M)† z_R, z_L, z_R — нули с Γ₇ = ±1
            def chir_(s_):   # ИСПРАВЛЕНО 28.10: деление по знаку ⟨Γ₇⟩ было ошибкой (базис eigh не киральный, 6/2 и 5/3); проекция на Γ₇ = ±1. Строки «юкава семейства» до исправления неверны, ΔE — верны
                u, sv, _ = la.svd(np.kron(np.eye(m), (np.eye(d) + s_ * g7) / 2) @ Zl, full_matrices=False); return u[:, :int((sv > 1e-6).sum())]
            zL, zR = chir_(+1), chir_(-1)
            Yk = la.svdvals(zL.T @ np.kron(np.diag(f), M).conj().T @ zR)
            print('   канал %-8s оболочка |y′|² = %.3f (тип %s, меток %3d): ΔE/(a²Σf²) = %+.4f, щель семейства %.4f, юкава семейства %s' % (nm, s, ' '.join(types), int(f.sum()), (E - E0) / f.sum() / A ** 2, gap, ' '.join('%.3f' % x for x in Yk[:4])), flush=True)
print('готово')
if os.environ.get('PHASE'):                                                                  # относительная фаза частей 10 и 15: E(φ) на подкристаллах (тождество §242: E(0) = E(π); минимум?)
    for wi in [int(x) for x in os.environ.get('WORLDS', '4,1').split(',')]:
        lo, hi = edges[wi], edges[wi + 1]; ls = np.where(y2 < (lo + hi) / 2)[0]; m = len(ls); H = g['thin_H'](ls).toarray(); E0 = -0.5 * np.abs(la.eigvalsh(H)).sum()
        rim = (np.abs(y2[ls] - sorted(set(np.round(y2[ls], 9)))[-1]) < 1e-9).astype(float)
        def Eph(r, phi, p10):
            Dl = A * (np.kron(np.diag(p10), U) + r * np.exp(1j * phi) * np.kron(np.diag(rim), U @ J)); Hb = np.block([[H, Dl], [Dl.conj().T, -H.conj()]]); return -0.25 * np.abs(la.eigvalsh((Hb + Hb.conj().T) / 2)).sum() - E0
        for nm, p10 in (('10 ровный', np.ones(m)), ('10 на ободе', rim)):
            for r in (0.5, 1.0, 2.0):
                print('мир %d, %s, β/a = %.1f: ΔE при фазе 0/30/60/90/120/150/180°: %s' % (wi, nm, r, ' '.join('%.3f' % Eph(r, np.deg2rad(ph), p10) for ph in (0, 30, 60, 90, 120, 150, 180))), flush=True)

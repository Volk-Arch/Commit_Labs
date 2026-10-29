"""Уравнение щели на морях подкристаллов (проверка «озарения» другой сессии: пороги конденсации у миров 5917, 245, 13 по отдельности).
Для каждого мира: H = Σ Γ_a ⊗ iD_a на его метках (§192); классы меток (оболочка |y′|², тип n₀n_τ⁻¹n₁n_τ); каналы 10 (U/√8) и 15 (UJ/√6, B − L);
восприимчивость моря к спариванию второго порядка по классам, как gap2_31/subsea_31: χ_ij = ½ Re Σ_{m,n: E_mE_n > 0} D_i(m,n) D_j(m,n)* / (|E_m| + |E_n|),
D_i = V†(P_i ⊗ M̂)V* (плотно) или по секторам поворотов (мир 5917: блоки сектор ⊕ сопряжённый, как seaphase31). Порог контактного притяжения g на метку:
Δ_t = g (1/n_t) Σ χ_tt′ Δ_t′ ⇒ g_c = 1/μ_max, μ_max — наибольшее собственное diag(1/n)χ; режим порога f (профиль по классам).
Сверка: численный гессиан E_sea(a·f) при малом a (мир 13) против −a²·fᵀχf (множитель конвенции печатается).
NONLIN=1: минимизация E(a) = E_sea(a·f) + a²·Σ_t n_t f_t² / g вдоль режима порога при g = c·g_c(5917), c ∈ C (по умолчанию 1.5, 3) — величина конденсата по мирам при одной силе.
Запуск из goldlab: PYTHONUTF8=1 python checks/gapsub31.py   [WORLDS=1,4,17 NONLIN=1 C=1.5,3]"""
import os, sys, time, itertools, numpy as np, scipy.linalg as la, scipy.sparse as sp, scipy.optimize as opt
t0 = time.time(); _H = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(_H, 'worlds_overlap31.py'), encoding='utf-8').read(); src = src[:src.index('worlds = []; ZS = []')]
g = {'__file__': os.path.join(_H, 'worlds_overlap31.py'), '__name__': 'wo'}; exec(compile(src, 'worlds_overlap31.py', 'exec'), g)
n, d, y2, edges, G6, Y, TAU, R2 = g['n'], g['d'], g['y2'], g['edges'], g['G6'], g['Y'], g['TAU'], g['R2']
src2 = src[src.index('def sectors'):src.index('def zeros_world')]
src2 = src2.replace("    B = []\n    for kk, lst in cols.items():\n", "    B = []; KK = []\n    for kk, lst in cols.items():\n        KK.append(kk)\n").replace("    return B\n", "    return KK, B\n")
exec(compile(src2, 'sectors_k', 'exec'), g); sectors_k = g['sectors']
def Umat(eps):
    for r in range(7):
        for S in itertools.combinations(range(6), r):
            M = np.eye(d, dtype=complex)
            for a in S: M = M @ G6[a]
            if all(np.allclose(M @ a_.conj() @ M.conj().T, eps * a_) for a_ in G6): return M
U = Umat(1); J = sum(1j * G6[2 * j] @ G6[2 * j + 1] / 2 for j in range(3)); CH = [('10', U / np.sqrt(8.0)), ('15', U @ J / np.sqrt(np.trace(J @ J).real))]
ab = np.abs(Y); lev = [0.0, 1 / TAU, 1.0, TAU]; typ = [tuple(int((np.abs(ab[l] - v) < 1e-6).sum()) for v in lev) for l in range(n)]
NAMES = {17: '5917', 4: '245', 1: '13'}; WORLDS = [int(x) for x in os.environ.get('WORLDS', '1,4,17').split(',')]; RES = {}
for wi in WORLDS:
    lo, hi = edges[wi], edges[wi + 1]; ls = np.where(y2 < (lo + hi) / 2)[0]; m = len(ls); H = g['thin_H'](ls); N = m * d
    TY = sorted(set((round(float(y2[l]), 6), typ[l]) for l in ls)); T = len(TY); tix = np.array([TY.index((round(float(y2[l]), 6), typ[l])) for l in ls]); cnt = np.bincount(tix, minlength=T).astype(float)
    dense = N <= 4200
    if dense:
        e, V = la.eigh(H.toarray()); nzm = np.abs(e) > 1e-6; W = np.where((np.outer(e, e) > 0) & nzm[:, None] & nzm[None, :], 1.0 / (np.abs(e)[:, None] + np.abs(e)[None, :] + 1e-300), 0.0)
        Dt = []
        for nm, M in CH:
            for t in range(T): Dt.append(V.conj().T @ (sp.kron(sp.diags((tix == t).astype(float)), sp.csr_matrix(M)) @ V.conj()))
        chi = np.zeros((2 * T, 2 * T))
        for i in range(2 * T):
            WDi = W * Dt[i]
            for j in range(i, 2 * T): v = 0.5 * np.real(np.sum(WDi * Dt[j].conj())); chi[i, j] = v; chi[j, i] = v
        blocks = None
    else:
        KK, B = sectors_k(ls, H); key = {kk: i for i, kk in enumerate(KK)}; L_ = sorted(set(KK) | set(tuple((-x) % 8 for x in kk) for kk in KK))
        blocks = [(key.get(l), key.get(tuple((-x) % 8 for x in l))) for l in L_]
        EIG = [la.eigh((Bi.conj().T @ (H @ Bi)).toarray()) for Bi in B]
        PM = [sp.kron(sp.diags((tix == t).astype(float)), sp.csr_matrix(M)).tocsr() for nm, M in CH for t in range(T)]
        chi = np.zeros((2 * T, 2 * T))
        for p, q in blocks:
            if p is None or q is None: continue
            e1, V1 = EIG[p]; e2, V2 = EIG[q]; nz1 = np.abs(e1) > 1e-6; nz2 = np.abs(e2) > 1e-6
            W = np.where((np.outer(e1, e2) > 0) & nz1[:, None] & nz2[None, :], 1.0 / (np.abs(e1)[:, None] + np.abs(e2)[None, :] + 1e-300), 0.0)
            Dt = [V1.conj().T @ ((B[p].conj().T @ (PMi @ B[q].conj())).toarray()) @ V2.conj() for PMi in PM]
            for i in range(2 * T):
                WDi = W * Dt[i]
                for j in range(i, 2 * T): v = 0.5 * np.real(np.sum(WDi * Dt[j].conj())); chi[i, j] += v; chi[j, i] += (v if i != j else 0)
        e = None
    print('мир %s: %d меток, %d классов (оболочка, тип), N = %d, %s; перекрёстный 10×15 max %.1e; %.0f с' % (NAMES.get(wi, wi), m, T, N, 'плотно' if dense else '%d секторов' % len(B), np.abs(chi[:T, T:]).max(), time.time() - t0), flush=True)
    RES[wi] = {}
    for ci, (nm, M) in enumerate(CH):
        cc = chi[ci * T:(ci + 1) * T, ci * T:(ci + 1) * T]; A = np.diag(1 / cnt) @ cc; ev, EV = la.eig(A); i = np.argmax(ev.real); mu = ev[i].real; f = EV[:, i].real; f = f / f[np.argmax(np.abs(f))]
        perlab = cc.diagonal() / cnt; RES[wi][nm] = (mu, f, cc, cnt)
        print('  канал %s: порог g_c = 1/μ = %.4f (μ_max = %.4f); отклик на метку χ_tt/n_t: max %.4f (класс %s), медиана %.4f; режим порога по классам: %s' % (
            nm, 1 / mu, mu, perlab.max(), '%.3f %d%d%d%d' % (TY[int(np.argmax(perlab))][0], *TY[int(np.argmax(perlab))][1]), np.median(perlab), ' '.join('%.3f %d%d%d%d:%+.2f' % (TY[t][0], *TY[t][1], f[t]) for t in range(T) if abs(f[t]) > 0.05)), flush=True)
    # сверка конвенции: численный гессиан E_sea вдоль режима канала 10 (плотные миры)
    if dense:
        mu, f, cc, _ = RES[wi]['10']; prof_l = f[tix]; Dl0 = sp.kron(sp.diags(prof_l), sp.csr_matrix(CH[0][1])).toarray(); Hd = H.toarray(); E0 = -0.5 * np.abs(e).sum()
        def Esea(a, Hd=Hd, Dl0=Dl0, E0=E0):                                                   # привязка на момент определения (иначе все миры берут последний)
            Hb = np.block([[Hd, a * Dl0], [a * Dl0.conj().T, -Hd.conj()]]); return -0.25 * np.abs(la.eigvalsh((Hb + Hb.conj().T) / 2)).sum() - E0
        a_ = 0.02; hess = -(Esea(a_) + Esea(-a_) - 0) / a_ ** 2; quad = f @ cc @ f
        print('  сверка: −E_sea(a f)/a² при a = %.2f: %.4f против fᵀχf = %.4f (отношение %.3f ⇒ E_sea ≈ −%.2f·a²·fᵀχf)' % (a_, hess / 2, quad, hess / 2 / quad, hess / 2 / quad), flush=True)
        RES[wi]['Esea'] = (Esea, prof_l)
    else:
        mu, f, cc, _ = RES[wi]['10']; prof_l = f[tix]
        def Esea_s(a, prof_l=prof_l, B=B, blocks=blocks, EIG=EIG, H=H):
            Dl = sp.kron(sp.diags(a * prof_l), sp.csr_matrix(CH[0][1])).tocsr(); E = 0.0
            for p, q in blocks:
                if p is None or q is None: continue
                Hp = (B[p].conj().T @ (H @ B[p])).toarray(); Hq = (B[q].conj().T @ (H @ B[q])).toarray(); D = (B[p].conj().T @ (Dl @ B[q].conj())).toarray()
                blk = np.block([[(Hp + Hp.conj().T) / 2, D], [D.conj().T, -np.conj((Hq + Hq.conj().T) / 2)]]); E += -0.25 * np.abs(la.eigvalsh(blk)).sum()
            return E - (-0.5 * sum(np.abs(ev_).sum() for ev_, _ in EIG))
        RES[wi]['Esea'] = (Esea_s, prof_l)
if os.environ.get('NONLIN', '0') != '0':
    gc0 = 1 / RES[17]['10'][0] if 17 in RES else float(os.environ.get('GC0', '15.647'))        # порог мира 5917 в канале 10 из предыдущего прогона
    for c in [float(x) for x in os.environ.get('C', '1.5,3').split(',')]:
        gg = c * gc0; print('сила g = %.2f·g_c(5917) = %.4f на метку:' % (c, gg), flush=True)
        for wi in WORLDS:
            mu, f, cc, cnt = RES[wi]['10']; Esea, prof_l = RES[wi]['Esea']; S2 = float((cnt * f ** 2).sum())
            Etot = lambda a: Esea(abs(a)) + a * a * S2 / gg
            if c == float(os.environ.get('C', '1.5,3').split(',')[0]):
                print('   мир %4s: E_sea(a·f) при a = 0.01, 0.03, 0.1, 0.3: %s (линейная часть — семейство, квадратичная — море)' % (NAMES.get(wi, wi), ' '.join('%.4f' % Esea(a) for a in (0.01, 0.03, 0.1, 0.3))), flush=True)
            r_ = opt.minimize_scalar(Etot, bounds=(0.0, float(os.environ.get('AMAX', '30'))), method='bounded', options={'xatol': 1e-3, 'maxiter': 60}); a_ = abs(r_.x)
            print('   мир %4s: g/g_c(свой) = %.2f; конденсат вдоль режима: a* = %.4f (E = %.4f), rms Δ по меткам %.4f; %.0f с' % (NAMES.get(wi, wi), gg * mu, a_, r_.fun, a_ * np.sqrt((cnt * f ** 2).sum() / cnt.sum()), time.time() - t0), flush=True)
print('готово, %.0f с' % (time.time() - t0), flush=True)

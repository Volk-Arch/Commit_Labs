"""К7ю (общий вид поля, env FIELD; Н2 — `track31-doc` §162): tilt — y_c·Γ₇ (наклон), g — Γ_c (спиновый вектор, однородный), g7 — iΓ_cΓ₇, y1 — y_c·1, yg — y_c·Γ_c. Основа — К7ю: юкавы защищённой тройки — точная матрица масс первого порядка на нулях перекрытия (журнал `track31-doc` §153).
Перекрытие D = 1 + Γ₇·V, V = sign H(M) (§151). Поле δH = −Σ_c n_c·F_c, F_c = y_c·Γ₇ («наклон» вдоль тонкой оси c = 0…5; заряд ±2 в плоскости c//2, §152).
Первый порядок точно: δV = Σ_{m,n} |m⟩⟨m|δH|n⟩⟨n|·(s_m − s_n)/(λ_m − λ_n) (разделённая разность знаковой функции; m, n — собственные векторы H в двух секторах, которые поле
связывает), δD = Γ₇δV; матрица масс на нулях Z: M_c = Z†·δD_c·Z; массы при направлении n — сингулярные числа Σ n_c M_c. Слияния секторов не нужно; вид каждой моды — по сектору.
Печать: проверка против прямого счёта §152; коэффициенты по осям; массы трёх видов при разных направлениях «Хиггса» n в R⁶ — когда все три различны."""
import os, sys, math, time, json, numpy as np, scipy.linalg as la, scipy.sparse as sp
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
exec(open(os.path.join(_D, 'vac3_31.py'), encoding='utf-8').read().split("E0, m0 = evalE")[0])
rho = float(os.environ.get('RHO', '0.2')); Mo = float(os.environ.get('MO', '11.7')); eps = 0.01 + rho * np.array([1, 1, -2]) / math.sqrt(6)
def spec_j(kk):
    s_ = [j for j in range(3) if kk[j] in (3, 5)]; return s_[0] if len(s_) == 1 else -1
S = {}
for kk in list(blk):
    h0, g7, _ = blk[kk]; Hs = h0 - Mo * g7 - sum(e_ * Pb for e_, Pb in zip(eps, blkP[kk])); Hs = (Hs + Hs.conj().T) / 2
    e, U = la.eigh(Hs); s = np.sign(e); Dv = np.eye(len(e)) + g7 @ ((U * s) @ U.conj().T)
    _, sv, Wh = la.svd(Dv); Z = Wh[sv < 1e-9].conj().T
    if Z.shape[1]:                                                                                # нули — киральные: базис из собственных векторов Γ₇ на нуль-пространстве
        c7, R = la.eigh(Z.conj().T @ g7 @ Z); Z = Z @ R
    S[kk] = (e, U, s, Z, g7, np.round(c7, 6) if Z.shape[1] else np.zeros(0))
    del blkP[kk]
del blk
zk = [kk for kk in S if S[kk][3].shape[1]]; off = {}; n0 = 0
for kk in zk: off[kk] = n0; n0 += S[kk][3].shape[1]
lab = np.zeros(n0, int); chi = np.zeros(n0)
for kk in zk: lab[off[kk]:off[kk] + S[kk][3].shape[1]] = spec_j(kk); chi[off[kk]:off[kk] + S[kk][3].shape[1]] = S[kk][5]
print('ρ = %.2f, M = %.3f: нулей перекрытия %d (виды тройки %s, прочие %d); киральность нулей ±1: %s   %.0f с'
      % (rho, Mo, n0, [int((lab == j).sum()) for j in range(3)], int((lab < 0).sum()), bool(np.allclose(np.abs(chi), 1, atol=1e-6)), time.time() - T0), flush=True)
NAX = 8 if os.environ.get('FIELD', 'tilt') in ('y3', 'g3') else 6
Mc = np.zeros((NAX, n0, n0), complex)
for c in range(NAX):
    FT = os.environ.get('FIELD', 'tilt'); g7m = G7[:d, :d].toarray(); Gc = G[c % 6]
    if FT in ('y3', 'g3'):
        ax = (c & 1, 2 + ((c >> 1) & 1), 4 + ((c >> 2) & 1))
        Sm = np.eye(d) if FT == 'y3' else 1j * np.array(G[ax[0]]) @ np.array(G[ax[1]]) @ np.array(G[ax[2]]); fy = Y[:, ax[0]] * Y[:, ax[1]] * Y[:, ax[2]] if FT == 'y3' else np.ones(n)
    else:
        Sm = {'tilt': g7m, 'g': Gc, 'g7': 1j * Gc @ g7m, 'y1': np.eye(d), 'yg': Gc}[FT]; fy = np.ones(n) if FT in ('g', 'g7') else Y[:, c]
    Sm = 0.5 * (Sm + Sm.conj().T)
    F = sp.kron(sp.diags(fy), sp.csr_matrix(Sm)).tocsr(); l = c // 2
    for A in zk:
        for B in zk:
            if FT in ('y3', 'g3'):
                if any((A[q] - B[q]) % 8 not in (2, 6) for q in range(3)): continue
            elif any(A[q] != B[q] for q in range(3) if q != l) or (A[l] - B[l]) % 8 not in (2, 6): continue
            eA, UA, sA, ZA, gA, _ = S[A]; eB, UB, sB, ZB, _, _ = S[B]
            X = UA.conj().T @ ((Bs[A].conj().T @ (F @ Bs[B])).toarray() @ UB)
            dS = sA[:, None] - sB[None, :]; K = np.where(dS != 0, dS / np.where(dS != 0, eA[:, None] - eB[None, :], 1.0), 0.0)
            dD = gA @ (UA @ ((K * (-X)) @ UB.conj().T))
            Mc[c][off[A]:off[A] + ZA.shape[1], off[B]:off[B] + ZB.shape[1]] = ZA.conj().T @ dD @ ZB
np.save(os.path.join(_D, '..', '..', 'work', 'ov6y_%s_r%g_M%g.npy' % (os.environ.get('FIELD', 'tilt'), rho, Mo)), Mc)
json.dump({'lab': lab.tolist(), 'chi': chi.tolist()}, open(os.path.join(_D, '..', '..', 'work', 'ov6y_%s_r%g_M%g.json' % (os.environ.get('FIELD', 'tilt'), rho, Mo)), 'w'))
def masses(n):
    Mt = np.tensordot(np.asarray(n, float), Mc, 1); u, sv, vh = la.svd(Mt); out = []
    for i in np.argsort(sv):
        w = np.abs(u[:, i]) ** 2 + np.abs(vh[i]) ** 2; sp_ = [w[lab == j].sum() for j in (0, 1, 2, -1)]
        out.append((sv[i], (0, 1, 2, -1)[int(np.argmax(sp_))], max(sp_) / 2))
    return out
def show(nm, n):
    o = masses(n); per = {j: sorted([round(x[0], 7) for x in o if x[1] == j and x[0] > 1e-9]) for j in (0, 1, 2, -1)}
    lv = sorted(set(round(x[0], 6) for x in o if x[0] > 1e-9))
    print('  %-28s уровни масс (×1, на единицу поля): %s; по видам: в0 %s | в1 %s | в2 %s | прочие %s'
          % (nm, ' '.join('%.3e' % x for x in lv), per[0][:2], per[1][:2], per[2][:2], per[-1][:2]), flush=True)
print('эрмитовость (M_c должна быть антиэрм./эрм. по паре L–R): ‖M_c − M_c†‖/‖M_c‖ = %s' % ' '.join('%.1e' % (np.abs(m - m.conj().T).max() / max(np.abs(m).max(), 1e-30)) for m in Mc))

for c in range(NAX): show('ось/набор %d' % c, np.eye(NAX)[c])
dirs = {'поровну, оси 0,2,4': [1, 0, 1, 0, 1, 0], 'поровну, оси 1,3,5': [0, 1, 0, 1, 0, 1], 'поровну все 6': [1] * 6,
        'пара 0+1 поровну': [1, 0, 1, 0, 0, 0], 'пара: ось 0 и ось 3': [1, 0, 0, 1, 0, 0], 'фазы 0°, 120°, 240°': [1, 0, -0.5, 0.866, -0.5, -0.866]}
for nm, n in (dirs.items() if NAX == 6 else [('поровну все 8 наборов', [1] * 8)]): show(nm, np.array(n, float) / np.linalg.norm(n))
rng = np.random.default_rng(1)
for i in range(4): n = rng.normal(size=NAX); show('случайное %d' % i, n / np.linalg.norm(n))
Lx = chi > 0; Rx = chi < 0
for nm, nv in (('поровну', np.ones(NAX)), ('первый', np.eye(NAX)[0])):
    Mt = np.tensordot(nv / np.linalg.norm(nv), Mc, 1)
    B = np.array([[np.linalg.norm(Mt[np.ix_((lab == i) & Lx, (lab == j) & Rx)]) for j in (0, 1, 2)] for i in (0, 1, 2)])
    print('  блоки L(вид i) × R(вид j), норма, поле «%s»:\n%s' % (nm, '\n'.join('     ' + ' '.join('%9.4f' % x for x in row) for row in B)), flush=True)
print('К7ю-итог. готово')

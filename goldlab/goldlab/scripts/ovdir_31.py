"""Ступени 1–2 плана (журнал `track31-doc` §172): ярлыки нулей и дираковский канал.
(1а) Семья против цвета: спиновые генераторы SU(4) (Σ_ab = (i/2)Γ_aΓ_b — то, на что действуют глюоны на связях, §112) на нулевом пространстве перекрытия: доля, остающаяся в своём
     поколении, и доля, переводящая поколение i в j ≠ i. Плюс веса: знаки S_j нулей (как §170) против спинорных знаков из зарядов сектора (минус орбитальный знак e^{iπ} своей плоскости, §137).
(1б) C = U·K явно: переводит ли правые нули на левые (полностью?), сохраняет ли поколение, как связывает секторы.
(2)  Дираковская (голоморфная, как 16·16·10 в SO(10)) юкава: тонкий множитель Y_ab[φ] = ⟨C z_a^L| φ |z_b^R⟩ = Σ_ℓ φ(ℓ) z_a(ℓ)ᵀ U† z_b(ℓ) — бесцветная (4 ⊗ 4̄ ∋ 1) свёртка; φ — тонкий профиль
     Хиггса (толстая часть — бидублет, вне счёта). Сингулярные числа по поколениям при разных профилях φ."""
import os, sys, math, time, itertools, numpy as np, scipy.linalg as la, scipy.sparse as sp
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
exec(open(os.path.join(_D, 'vac3_31.py'), encoding='utf-8').read().split("E0, m0 = evalE")[0])
Gm = [np.array(g, complex) for g in G]; g7 = G7[:d, :d].toarray()
ns = la.null_space(np.vstack([np.kron(Gm[a].conj().T, np.eye(d)) - np.kron(np.eye(d), Gm[a]) for a in range(6)]))
U = ns[:, 0].reshape(d, d, order='F'); U = U / np.sqrt(np.abs(U @ U.conj().T)[0, 0])
print('U: невязка %.1e, унитарность %.1e, UᵀU* = %s' % (max(np.abs(U @ Gm[a].conj() - Gm[a] @ U).max() for a in range(6)), np.abs(U @ U.conj().T - np.eye(d)).max(),
      '+1' if np.allclose(U @ U.conj(), np.eye(d)) else ('−1' if np.allclose(U @ U.conj(), -np.eye(d)) else '?')), flush=True)
Cv = lambda V: np.einsum('xy,ly->lx', U, V.conj())                                                  # C на поле (n, d)
Sig = {}
for a, b in itertools.combinations(range(6), 2): Sig[(a, b)] = 0.5j * Gm[a] @ Gm[b]
def cls(ab):
    a, b = ab
    if a // 2 == b // 2: return 'картан S_%d' % (a // 2)
    return 'между плоскостями'
# профиль Хиггса в тонком слое
Hc = H0.tocsr(); Wl = np.array([np.real(np.trace(g7 @ Hc[i*d:(i+1)*d, i*d:(i+1)*d].toarray())) / d for i in range(n)]); Wr = np.round(Wl, 1)
yp = np.stack([Y[:, 2*j] ** 2 + Y[:, 2*j+1] ** 2 for j in range(3)], 1); y2 = yp.sum(1)
cen = (Wr == 8.3).astype(float); side = (Wr == 9.1); sg_ = [side & (np.argmin(yp, 1) == j) for j in range(3)]
prof = {'постоянный (1)': np.ones(n), 'центр. ямка': cen, 'боковые ямки': side.astype(float), 'бок. ямка пл. 2': sg_[2].astype(float),
        'бок. ямка пл. 0': sg_[0].astype(float), 'e^{−(W−W_min)}': np.exp(-(Wl - Wl.min())), '1/W': 1 / Wl, '|y|²': y2 / y2.mean(), 'y² пл. 0': yp[:, 0] / yp[:, 0].mean(), 'y² пл. 2': yp[:, 2] / yp[:, 2].mean()}
def spec_j(kk):
    s_ = [j for j in range(3) if kk[j] in (3, 5)]; return s_[0] if len(s_) == 1 else -1
def sgn_from_sector(kk, j):                                                                          # спинорные знаки по плоскостям из зарядов (снят орбитальный знак своей плоскости)
    out = []
    for p in range(3):
        k = (kk[p] - (4 if p == j else 0)) % 8; out.append('+' if k == 1 else ('−' if k == 7 else '?'))
    return ''.join(out)
for rho, Mo in [tuple(float(v) for v in x.split(':')) for x in os.environ.get('PTS', '0.2:11.466,0:12.555').split(',')]:
    eps = 0.01 + rho * np.array([1, 1, -2]) / math.sqrt(6); Z = []
    for kk, (h0, gg, _) in blk.items():
        Hs = h0 - Mo * gg - sum(e_ * Pb for e_, Pb in zip(eps, blkP[kk])); Hs = (Hs + Hs.conj().T) / 2
        e, Uq = la.eigh(Hs); _, sv, Wh = la.svd(np.eye(len(e)) + gg @ ((Uq * np.sign(e)) @ Uq.conj().T)); z = Wh[sv < 1e-9].conj().T
        if z.shape[1] == 0: continue
        c7, R = la.eigh(z.conj().T @ gg @ z); z = z @ R; V = (Bs[kk] @ z).reshape(n, d, -1)
        for i in range(z.shape[1]): Z.append(dict(kk=kk, j=spec_j(kk), side='L' if c7[i] > 0 else 'R', v=V[:, :, i]))
    L = [x for x in Z if x['side'] == 'L']; R = [x for x in Z if x['side'] == 'R']
    print('\n=== ρ = %.2f, M = %.3f: нулей L %d, R %d; поколения L %s   %.0f с' % (rho, Mo, len(L), len(R), [x['j'] for x in L], time.time() - T0), flush=True)
    # веса: измеренные знаки S_j против знаков из сектора
    for x in L + R:
        w_ = [np.real(np.einsum('lx,xy,ly->', x['v'].conj(), 0.5j * Gm[2*p] @ Gm[2*p+1], x['v'])) for p in range(3)]
        x['meas'] = ''.join('+' if t > 0 else '−' for t in w_); x['spin'] = sgn_from_sector(x['kk'], x['j']); x['w'] = w_
    for side_ in ('L', 'R'):
        print('  %s: %s' % (side_, '; '.join('пок.%d %s изм.%s спин%s' % (x['j'], ''.join(map(str, x['kk'])), x['meas'], x['spin']) for x in Z if x['side'] == side_)), flush=True)
    agree = np.mean([x['meas'] == x['spin'] for x in Z]); flip = np.mean([all((x['meas'][p] == x['spin'][p]) != (p == x['j']) for p in range(3)) for x in Z])
    print('  знаки S_j = спинорные из сектора: %.2f; совпадают всюду, кроме своей плоскости: %.2f' % (agree, flip), flush=True)
    # (1а) цветовые генераторы на левых нулях
    for side_, S_ in (('L', L), ('R', R)):
        m = len(S_); Vs = np.stack([x['v'] for x in S_], 2); js = np.array([x['j'] for x in S_]); tot = {};
        for ab, Sm in Sig.items():
            A = np.einsum('lxa,xy,lyb->ab', Vs.conj(), Sm, Vs); full = sum(np.linalg.norm(np.einsum('xy,lyb->lxb', Sm, Vs)[:, :, q]) ** 2 for q in range(m))
            same = (js[:, None] == js[None, :]); t = tot.setdefault(cls(ab), np.zeros(3))
            t += [np.sum(np.abs(A[same]) ** 2), np.sum(np.abs(A[~same]) ** 2), full]
        print('  (1а) %s: генераторы SU(4) по спинору — доля в своём поколении / в чужом / вне нулей: %s' % (side_, '; '.join('%s %.3f / %.2e / %.3f' % (k, v[0] / v[2], v[1] / v[2], 1 - (v[0] + v[1]) / v[2]) for k, v in tot.items())), flush=True)
    # (1б) C
    P = np.array([[np.sum(a['v'].conj() * Cv(b['v'])) for b in R] for a in L])
    svP = la.svdvals(P); gp = sum(abs(P[i, k]) ** 2 for i in range(len(L)) for k in range(len(R)) if L[i]['j'] == R[k]['j']) / max(np.sum(np.abs(P) ** 2), 1e-30)
    pairs = ['%s→%s' % (''.join(map(str, R[k]['kk'])), ''.join(map(str, L[int(np.argmax(np.abs(P[:, k])))]['kk']))) for k in range(len(R))]
    print('  (1б) C: правые → левые, сингулярные числа ⟨z_L|C z_R⟩: %s; доля в своём поколении %.6f; секторы %s' % (' '.join('%.3f' % s for s in svP), gp, ' '.join(pairs)), flush=True)
    # (2) юкава Y[φ]
    for nm, ph in prof.items():
        Yb = np.array([[np.sum(ph[:, None] * Cv(a['v']).conj() * b['v']) for b in R] for a in L])
        out = []; offd = 0.0
        for g in sorted(set(x['j'] for x in L)):
            il = [i for i, x in enumerate(L) if x['j'] == g]; ir = [k for k, x in enumerate(R) if x['j'] == g]
            out.append('пок.%d: %s' % (g, ' '.join('%.4f' % s for s in la.svdvals(Yb[np.ix_(il, ir)]))))
            offd += sum(abs(Yb[i, k]) ** 2 for i in il for k in range(len(R)) if R[k]['j'] != g)
        print('  (2) φ = %-16s %s | вне поколений %.1e' % (nm, ' | '.join(out), math.sqrt(offd)), flush=True)
    # (2б) тождество: при партнёре z_R = C z_L юкава = среднее φ по плотности поколения; «выбор один за раз» в бесцветном канале — матрица T_gh = Σ_ℓ ρ_g ρ_h
    rho_g = {}
    for g in sorted(set(x['j'] for x in L)):
        rho_g[g] = sum((np.abs(x['v']) ** 2).sum(1) for x in L if x['j'] == g) / 4
    for nm in ('центр. ямка', 'бок. ямка пл. 0'):
        print('  (2б) ⟨φ⟩ по плотности поколений, φ = %s: %s' % (nm, ' / '.join('%.4f' % (prof[nm] @ rho_g[g]) for g in sorted(rho_g))), flush=True)
    gs = sorted(rho_g); T = np.array([[rho_g[g] @ rho_g[h] for h in gs] for g in gs]) * n
    lam, vec = la.eigh(T); o = np.argsort(-lam)
    print('  (2б) бесцветный канал щели T_gh = n·Σρ_gρ_h:\n%s\n       собственные числа %s; векторы (массы поколений в «первом выборе»): %s'
          % ('\n'.join('       ' + ' '.join('%.3f' % v for v in r) for r in T), ' '.join('%.3f' % lam[i] for i in o), ' | '.join('(%s)' % ', '.join('%.3f' % abs(v) for v in vec[:, i]) for i in o)), flush=True)
    # (1а′) цветовые генераторы — по поколениям отдельно (универсальность заряда)
    Vs = np.stack([x['v'] for x in L], 2); js = np.array([x['j'] for x in L])
    for g in gs:
        sel = np.where(js == g)[0]; row = []
        for nm_, abl in (('S_0', [(0, 1)]), ('S_1', [(2, 3)]), ('S_2', [(4, 5)]), ('между', [ab for ab in Sig if cls(ab) == 'между плоскостями'])):
            num_ = den_ = 0.0
            for ab in abl:
                A = np.einsum('lxa,xy,lyb->ab', Vs[:, :, sel].conj(), Sig[ab], Vs[:, :, sel]); num_ += np.sum(np.abs(A) ** 2); den_ += sum(np.linalg.norm(np.einsum('xy,ly->lx', Sig[ab], Vs[:, :, q])) ** 2 for q in sel)
            row.append('%s %.3f' % (nm_, num_ / den_))
        print('  (1а′) поколение %d: доля генераторов, остающаяся в своём поколении: %s' % (g, ', '.join(row)), flush=True)
print('ступени 1–2: готово   %.0f с' % (time.time() - T0))

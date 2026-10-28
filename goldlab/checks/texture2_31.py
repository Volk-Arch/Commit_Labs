"""Текстура масс трёх семейств подкристаллов τ (миры 5917, 245, 13) с КОМПЛЕКСНЫМИ элементами. texture31 брал у каждого блока (k, i, j) модуль (первое сингулярное
число), и относительные фазы элементов между мирами k, каналами и парами (i, j) терялись — суммы амплитуд там были суммами модулей. Здесь полная матрица юкав
Y = Z_Lᵀ (f ⊗ M)† Z_R (12 × 12: три семейства × 4 нуля; Z_L, Z_R — нули с Γ₇ = ±1, базис один для всех k и каналов), лептонная часть Y_л = Z_Lᵀ (f ⊗ M)† (1 ⊗ P_л) Z_R
(P_л — проектор на J = ±3/2), кварковая Y_к — с P_к = 1 − P_л. Проверки: Y = Y_л + Y_к; на L-стороне лептонная часть отфильтрована сопряжённым проектором P_л*
(норма «лептон R ↔ кварк L» = 0); ранги 3 и 9; кварковые сингулярные числа тройками. Профили: 10 ровный на мире k (mask), 10 на ободе k, 15 на ободе k.
Печать: лептонные 3 × 3 с фазами (калибровка: m_11, m_12, m_22, m_23, m_33 опорной матрицы — 10 ровный на мире 5917 — вещественные положительные; остальные фазы
физические); кварковые — модули блоков. Массы при наборах амплитуд AMP="a0,a1,a2;b0,b1,b2;phi0,phi1,phi2[;c0,c1,c2]" (a — 10 ровный, b — 15 обод, φ — фаза 15, c — 10 обод),
несколько через |. Подгонка отношений лептон/кварк (1.5, 4, 0.4) при фазах 0/π, 90°, 0 и свободных, с мерой сокращений Σ|слагаемых|/|сумма| на диагонали.
Запуск из goldlab: PYTHONUTF8=1 python checks/texture2_31.py   [FIT=0 — без подгонки]"""
import os, sys, time, itertools, numpy as np, scipy.linalg as la, scipy.optimize as opt
t0 = time.time()
_H = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(_H, 'worlds_overlap31.py'), encoding='utf-8').read(); src = src[:src.index('worlds = []; ZS = []')]
g = {'__file__': os.path.join(_H, 'worlds_overlap31.py'), '__name__': 'wo'}; exec(compile(src, 'worlds_overlap31.py', 'exec'), g)
n, d, y2, edges, G6, g7 = g['n'], g['d'], g['y2'], g['edges'], g['G6'], g['g7']
def Umat(eps):
    for r in range(7):
        for S in itertools.combinations(range(6), r):
            M = np.eye(d, dtype=complex)
            for a in S: M = M @ G6[a]
            if all(np.allclose(M @ a_.conj() @ M.conj().T, eps * a_) for a_ in G6): return M
U = Umat(1); J = sum(1j * G6[2 * j] @ G6[2 * j + 1] / 2 for j in range(3))
ev, EV = la.eigh(J); sel = np.abs(np.abs(ev) - 1.5) < 1e-6; Plep = EV[:, sel] @ EV[:, sel].conj().T; Pq = np.eye(d) - Plep
def app(f, M, X): return (f[:, None, None] * np.einsum('ab,nbk->nak', M.conj().T, X.reshape(n, d, -1))).reshape(n * d, -1)   # (f ⊗ M)† X поблочно
def proj(P, X): return np.einsum('ab,nbk->nak', P, X.reshape(n, d, -1)).reshape(n * d, -1)
W = [17, 4, 1]; NAMES = {17: '5917', 4: '245', 1: '13'}; fam = {}; mask = {}; rim = {}
for wi in W:
    lo, hi = edges[wi], edges[wi + 1]; ls = np.where(y2 < (lo + hi) / 2)[0]; Zw, gap = g['zeros_world'](ls); Zw = np.asarray(Zw, dtype=complex)
    # киральность: базис нулей от eigh/секторов не обязан быть собственным для Γ₇ (texture31/crossyuk31 делили по знаку ⟨Γ₇⟩ — у плотных миров это давало 6/2 и 5/3);
    # нулевое пространство Γ₇-инвариантно ({H, Γ₇} = 0) ⇒ проектируем на Γ₇ = ±1 и ортонормируем
    def chir(sgn):
        u, s, vh = la.svd(proj((np.eye(d) + sgn * g7) / 2, Zw), full_matrices=False); return u[:, :int((s > 1e-6).sum())]
    fam[wi] = (chir(+1), chir(-1))
    mask[wi] = (y2 < (lo + hi) / 2).astype(float); s = sorted(set(np.round(y2[ls], 9)))[-1]; rim[wi] = ((np.abs(y2 - s) < 1e-9) & (y2 < (lo + hi) / 2)).astype(float)
    print('мир %s: нулей %d (Γ₇ = +1: %d, −1: %d), щель %.3f, меток %d, обод |y′|² = %.3f (%d меток); %.0f с' % (NAMES[wi], Zw.shape[1], fam[wi][0].shape[1], fam[wi][1].shape[1], gap, len(ls), s, int(rim[wi].sum()), time.time() - t0), flush=True)
ZL = np.hstack([fam[w][0] for w in W]); ZR = np.hstack([fam[w][1] for w in W])                                        # 47336 × 12
PROF = [('10 ровный', mask, U), ('10 обод', rim, U), ('15 обод', rim, U @ J)]
Yl = {}; Yq = {}
for nm, prof, M in PROF:
    for k in W:
        Yl[(nm, k)] = ZL.T @ app(prof[k], M, proj(Plep, ZR)); Yq[(nm, k)] = ZL.T @ app(prof[k], M, proj(Pq, ZR))
        full = ZL.T @ app(prof[k], M, ZR); cross = proj(Plep.conj(), ZL).T @ app(prof[k], M, proj(Pq, ZR)); crossq = proj(Pq.conj(), ZL).T @ app(prof[k], M, proj(Plep, ZR))
        sl = la.svdvals(Yl[(nm, k)]); sq = la.svdvals(Yq[(nm, k)])
        print('проверка %-9s мир %4s: |Y − Y_л − Y_к| = %.1e; L-кварк↔R-лептон %.1e, L-лептон↔R-кварк %.1e; σ(Y_л) = %s; σ(Y_к) = %s' % (nm, NAMES[k], la.norm(full - Yl[(nm, k)] - Yq[(nm, k)]),
              la.norm(crossq), la.norm(cross), ' '.join('%.3f' % x for x in sl[:4]), ' '.join('%.3f' % x for x in sq[:10])), flush=True)
# лептонные 3 × 3 с фазами: ℓ_i = z_L(i) v_i (v_i — главный правый сингулярный вектор (1 ⊗ P_л*) z_L(i)), r_j = z_R(j) w_j (из (1 ⊗ P_л) z_R(j))
lv = []; rv = []
for wi in W:
    _, s, vh = la.svd(proj(Plep.conj(), fam[wi][0]), full_matrices=False); lv.append(fam[wi][0] @ vh[0].conj()); sL = s
    _, s, vh = la.svd(proj(Plep, fam[wi][1]), full_matrices=False); rv.append(fam[wi][1] @ vh[0].conj())
    print('семейство %4s: сингулярные числа лептонной части L-нулей %s, R-нулей %s' % (NAMES[wi], ' '.join('%.3f' % x for x in sL), ' '.join('%.3f' % x for x in s)), flush=True)
LV = np.column_stack(lv); RV = np.column_stack(rv)
m3 = {key: LV.T @ app(prof[k], M, RV) for (nm, prof, M) in PROF for k in W for key in [(nm, k)]}
ref = m3[('10 ровный', 17)]
# калибровка фаз: α_i (L), β_j (R); m_ij → e^{i(α_i + β_j)} m_ij; m_11, m_12, m_22, m_23, m_33 опорной — вещественные положительные
al = np.zeros(3); be = np.zeros(3)
be[0] = -np.angle(ref[0, 0]); be[1] = -np.angle(ref[0, 1]); al[1] = -np.angle(ref[1, 1] * np.exp(1j * be[1])); be[2] = -np.angle(ref[1, 2] * np.exp(1j * al[1])); al[2] = -np.angle(ref[2, 2] * np.exp(1j * be[2]))
G = np.exp(1j * (al[:, None] + be[None, :]))
for key in m3: m3[key] = m3[key] * G
def fmt(z): return '%.3f∠%+4.0f°' % (abs(z), np.degrees(np.angle(z))) if abs(z) > 5e-4 else '   0      '
print('лептонные матрицы 3 × 3 (строки L: 5917, 245, 13; столбцы R: те же; модуль∠фаза; калибровка по опорной «10 ровный, мир 5917»):')
for nm, prof, M in PROF:
    for k in W:
        m = m3[(nm, k)]; chk = la.norm(np.sort(la.svdvals(m))[::-1] - np.sort(la.svdvals(Yl[(nm, k)]))[::-1][:3])
        print('  %-9s мир %4s (σ 3×3 = σ(Y_л): расх. %.1e):' % (nm, NAMES[k], chk))
        for i in range(3): print('      ' + '  '.join(fmt(m[i, j]) for j in range(3)), flush=True)
print('блоки полной Y (4 × 4 на пару семейств): диагональные — все 4 сингулярных числа (при точной SU(4): лептон + три равных кварка), внедиагональные — первое; затем кварковые блоки Y_к (3 числа):')
for nm, prof, M in PROF:
    for k in W:
        Yf = Yl[(nm, k)] + Yq[(nm, k)]; Q = Yq[(nm, k)]
        print('  %-9s мир %4s: ' % (nm, NAMES[k]) + '  '.join(('%s: %s' % (NAMES[W[i]], ' '.join('%.3f' % x for x in la.svdvals(Yf[4 * i:4 * i + 4, 4 * i:4 * i + 4])))) for i in range(3))
              + ' | смеш. ' + ' '.join('%s→%s %.3f' % (NAMES[W[i]], NAMES[W[j]], la.svdvals(Yf[4 * i:4 * i + 4, 4 * j:4 * j + 4])[0]) for i in range(3) for j in range(3) if i != j)
              + ' | кварки: ' + ' '.join('%s %s' % (NAMES[W[i]], '/'.join('%.3f' % x for x in la.svdvals(Q[4 * i:4 * i + 4, 4 * i:4 * i + 4])[:3])) for i in range(3)), flush=True)
# массы: сингулярные числа сумм Y_л и Y_к
def masses(a, b, phi, c=(0, 0, 0)):
    Sl = sum(a[ki] * Yl[('10 ровный', k)] + c[ki] * Yl[('10 обод', k)] + b[ki] * np.exp(1j * phi[ki]) * Yl[('15 обод', k)] for ki, k in enumerate(W))
    Sq = sum(a[ki] * Yq[('10 ровный', k)] + c[ki] * Yq[('10 обод', k)] + b[ki] * np.exp(1j * phi[ki]) * Yq[('15 обод', k)] for ki, k in enumerate(W))
    sl = la.svdvals(Sl)[:3]; sq = la.svdvals(Sq)[:9]; return sl, sq
def cancel(a, b, phi, c=(0, 0, 0)):
    """мера сокращений: max по диагонали лептонной 3×3 от Σ|слагаемых| / |сумма|"""
    out = []
    for i in range(3):
        tt = [a[ki] * m3[('10 ровный', k)][i, i] for ki, k in enumerate(W)] + [c[ki] * m3[('10 обод', k)][i, i] for ki, k in enumerate(W)] + [b[ki] * np.exp(1j * phi[ki]) * m3[('15 обод', k)][i, i] for ki, k in enumerate(W)]
        s = abs(sum(tt)); out.append(sum(abs(x) for x in tt) / s if s > 1e-12 else np.inf)
    return max(out)
AMPS = os.environ.get('AMP', '1,1,1;0,0,0;0,0,0|1,0,0;0,0,0;0,0,0|1,0.019,0.00013;0,0,0;0,0,0|1,1,1;1,1,1;0,0,0|1,1,1;1,1,1;3.1416,3.1416,3.1416|1,1,1;1,1,1;1.5708,1.5708,1.5708|'
                     '1,1,0;0,1,0;0,0,0|1,1,0;0,1,0;3.1416,3.1416,3.1416|1,0.3,0;0,0.5,0;0,0,0|0,0,0;0,0,0;0,0,0;1,1,1|0,0,0;1,1,1;0,0,0;1,1,1|0,0,0;1,1,1;3.1416,3.1416,3.1416;1,1,1').split('|')
print('массы (сингулярные числа, по убыванию; кварки — тройки, печатаются 1-е из троек и расхождение внутри троек) и отношения лептон/кварк по поколениям (тяж→лёг):')
for spec in AMPS:
    parts = [[float(x) for x in p.split(',')] for p in spec.split(';')]; a, b, phi = parts[:3]; c = parts[3] if len(parts) > 3 else (0, 0, 0)
    sl, sq = masses(a, b, phi, c); trip = sq.reshape(3, 3); dev = np.abs(trip - trip[:, :1]).max()
    print('  a = %s, b = %s, φ = %s%s: лептоны %s; кварки %s (тройки ±%.1e); l/q %s; сокращения %.1f' % (a, b, ['%.2f' % p for p in phi], (', c = %s' % c) if len(parts) > 3 else '',
          ' '.join('%.4f' % x for x in sl), ' '.join('%.4f' % x for x in trip[:, 0]), dev, ' '.join('%.3f' % (x / y) if y > 1e-12 else 'inf' for x, y in zip(sl, trip[:, 0])), cancel(a, b, phi, c)), flush=True)
if os.environ.get('FIT', '1') != '0':
    TARGET = np.array([1.5, 4.0, 0.4]); rng = np.random.default_rng(0)
    def ratios(x, phis):
        sl, sq = masses(x[:3], x[3:6], phis); return sl / np.maximum(sq[::3], 1e-12), sl, sq[::3]
    def loss(x, phis=None):
        ph = x[6:9] if phis is None else phis; r, _, _ = ratios(x, ph); return float(((np.log(np.maximum(r, 1e-12)) - np.log(TARGET)) ** 2).sum())
    for nm, phis_list, free in (('фазы 0/π', list(itertools.product((0.0, np.pi), repeat=3)), False), ('фаза 90° у всех', [(np.pi / 2,) * 3], False), ('фаза 0 у всех', [(0.0,) * 3], False), ('фазы свободные', [None], True)):
        bb = None
        for phis in phis_list:
            for trial in range(12):
                x0 = np.concatenate([rng.uniform(0.05, 1.5, 6), rng.uniform(0, 2 * np.pi, 3) if free else []])
                r_ = opt.minimize(loss, x0, args=(None if free else np.array(phis),), method='Nelder-Mead', options={'maxiter': 6000, 'xatol': 1e-7, 'fatol': 1e-10})
                if bb is None or r_.fun < bb[0]: bb = (r_.fun, r_.x, (r_.x[6:9] if free else np.array(phis)))
        f, x, ph = bb; r, ml, mq = ratios(x, ph)
        print('подгонка (%s): невязка %.4f; a = %s, b = %s, φ = %s; l/q %s (цель 1.5 4.0 0.4); лептоны %s, кварки %s; сокращения %.1f; %.0f с' % (nm, f, ' '.join('%.3f' % v for v in x[:3]),
              ' '.join('%.3f' % v for v in x[3:6]), ' '.join('%.0f°' % np.degrees(p) for p in ph), ' '.join('%.2f' % v for v in r), ' '.join('%.4f' % v for v in ml), ' '.join('%.4f' % v for v in mq), cancel(x[:3], x[3:6], ph), time.time() - t0), flush=True)
    # то же с ограничением: все амплитуды одного знака (|a|, |b|), фазы свободные — достижимо ли без знаковых сокращений между мирами
    bb = None
    for trial in range(16):
        x0 = np.concatenate([rng.uniform(0.05, 1.5, 6), rng.uniform(0, 2 * np.pi, 3)])
        r_ = opt.minimize(lambda x: loss(np.concatenate([np.abs(x[:6]), x[6:]])), x0, method='Nelder-Mead', options={'maxiter': 6000, 'xatol': 1e-7, 'fatol': 1e-10})
        if bb is None or r_.fun < bb[0]: bb = (r_.fun, np.concatenate([np.abs(r_.x[:6]), r_.x[6:]]))
    f, x = bb; r, ml, mq = ratios(x, x[6:9])
    print('подгонка (амплитуды ≥ 0, фазы свободные): невязка %.4f; a = %s, b = %s, φ = %s; l/q %s; лептоны %s, кварки %s; сокращения %.1f' % (f, ' '.join('%.3f' % v for v in x[:3]),
          ' '.join('%.3f' % v for v in x[3:6]), ' '.join('%.0f°' % (np.degrees(p) % 360) for p in x[6:9]), ' '.join('%.2f' % v for v in r), ' '.join('%.4f' % v for v in ml), ' '.join('%.4f' % v for v in mq), cancel(x[:3], x[3:6], x[6:9])), flush=True)
print('готово, %.0f с' % (time.time() - t0), flush=True)

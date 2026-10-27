"""Независимая проверка (разбор 26 окт., §6 шаг 1): оператор первого порядка ИЗ ПОРЯДКА в модели 1 + 6 (время + шесть тонких осей), прочитанный
по ненулевым сингулярным числам (§182 отбросил его из-за кинематических нулей). Соглашения — как в ядре core.py: мир t = c·√τ, тень t′ = c′/√τ,
форма τc² − |Δy|²; окно (c′)²/τ + |y′|² < R² (в `ovlink_31` время было без √τ — здесь исправлено). Срез c = 0 (5917 меток самодуального куба);
слои — события с 0 < c ≤ CMAX (по умолчанию 1: два слоя c = τ⁻¹ и 1 — «ближайший слой» §35); F — ВСЕ отношения «метка среза ≺ событие слоя»
(§35: «ближайший слой, все отношения»); G = Σ_a Γ_a·Δy_a ∘ F·c^{−PW} (PW = 0 как в §35). Без Вильсона, без M, без графа по осям.
Чтение: по секторам поворотов на 90° (как `sec6_31`/`ovlinkD_31`) — размерности срез/слой, вынужденные (кинематические) нули = max(0, dim_срез − dim_слой),
лишние точные нули, низшие НЕнулевые сингулярные числа, Γ₇ их правых векторов на срезе, дома (вершины/рёбра/стена/обод), вид (сектор с k_j ∈ {3,5} ровно в одной плоскости).
Запуск из goldlab: PYTHONIOENCODING=utf-8 python checks/order16_31.py   [CMAX=1.62 — три слоя (τ = 1.6180 > 1.618!); PW=1 — вес 1/c]"""
import os, sys, math, time, numpy as np, scipy.linalg as la, scipy.sparse as sp
_S = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'goldlab', 'scripts')); sys.path.insert(0, _S)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')))
from worldgen31 import gammas
from k10_31 import thin_set_r, r_of_rho
T0 = time.time(); TAU = (1 + 5 ** 0.5) / 2; TAU_ = (1 - 5 ** 0.5) / 2
R = r_of_rho(0.24); CMAX = float(os.environ.get('CMAX', '1.0')); PW = float(os.environ.get('PW', '0'))
times = sorted({(round(a + b * TAU, 10), round(a + b * TAU_, 10)) for a in range(-8, 9) for b in range(-8, 9)
                if 1e-9 < a + b * TAU <= CMAX + 1e-9 and (a + b * TAU_) ** 2 / TAU < R * R})
_, c_, cp_, I0, w0 = thin_set_r(R); Y0 = c_[I0]; Q0 = (cp_[I0] ** 2).sum(1); n0 = len(Y0)
lay = []
for cv, cpv in times:
    rb2 = R * R - cpv ** 2 / TAU; _, cc, ccp, Il, wl = thin_set_r(math.sqrt(rb2)); lay.append((cv, cpv, cc[Il]))
print('R = %.4f; срез %d меток; слои (c, c′, меток): %s   %.0f с' % (R, n0, ' '.join('(%.3f, %+.3f, %d)' % (cv, cpv, len(Yv)) for cv, cpv, Yv in lay), time.time() - T0), flush=True)
# отношения срез → слой: τc² − |Δy|² > 0
rows_ev = []; cols_lab = []; dys = []; cts = []; Ylay = []; Tlay = []
off = 0
for cv, cpv, Yv in lay:
    lim = TAU * cv * cv
    for s in range(0, n0, 500):
        D2 = ((Y0[s:s+500, None, :] - Yv[None, :, :]) ** 2).sum(2); ii, jj = np.nonzero(D2 < lim - 1e-9)
        rows_ev.append(jj + off); cols_lab.append(ii + s); dys.append(Yv[jj] - Y0[ii + s]); cts.append(np.full(len(ii), cv))
    Ylay.append(Yv); Tlay.append(np.full(len(Yv), cv)); off += len(Yv)
rows_ev = np.concatenate(rows_ev); cols_lab = np.concatenate(cols_lab); dy = np.concatenate(dys); ct = np.concatenate(cts)
Ylay = np.concatenate(Ylay); Tlay = np.concatenate(Tlay); n1 = len(Ylay)
if os.environ.get('FIRSTHOP'):                    # ближайший тонкий слой ПО ПОРЯДКУ (prop16_31): у метки среза — первое время её присутствия (Δy = 0) и тонкие отношения
    thin = (np.abs(dy) > 1e-12).any(1); d2_ = (dy ** 2).sum(1); thr_c = {}         # с наименьшим c, не обходимые через её же нить ((i, 0) ≺ (i, c_p) ≺ (j, c))
    for q in np.nonzero(~thin)[0]: thr_c.setdefault(int(cols_lab[q]), []).append(float(ct[q]))
    byp = np.zeros(len(rows_ev), bool)
    for q in np.nonzero(thin)[0]:
        for cp in thr_c.get(int(cols_lab[q]), []):
            if cp < ct[q] - 1e-9 and TAU * (ct[q] - cp) ** 2 > d2_[q] + 1e-9: byp[q] = True; break
    first_thin = np.full(n0, np.inf); np.minimum.at(first_thin, cols_lab[thin & ~byp], ct[thin & ~byp])
    first_thr = np.full(n0, np.inf); np.minimum.at(first_thr, cols_lab[~thin], ct[~thin])
    keep = (thin & ~byp & (np.abs(ct - first_thin[cols_lab]) < 1e-9)) | (~thin & (np.abs(ct - first_thr[cols_lab]) < 1e-9))
    fv, fc = np.unique(np.round(first_thin, 3), return_counts=True)
    print('FIRSTHOP: оставлено %d из %d отношений (обойдено через нить %d); первый тонкий слой по меткам: %s' % (keep.sum(), len(keep), byp.sum(), ' '.join('%s:%d' % (v, k) for v, k in zip(fv, fc))), flush=True)
    rows_ev, cols_lab, dy, ct = rows_ev[keep], cols_lab[keep], dy[keep], ct[keep]
if os.environ.get('LINKS'):                       # связи порядка: отношение срез → B остаётся, только если нет C (в более ранних слоях) с A ≺ C ≺ B
    keep = np.ones(len(rows_ev), bool); Rl = sp.csr_matrix((np.ones(len(rows_ev)), (cols_lab, rows_ev)), shape=(n0, n1))
    for cB, _, _ in lay:
        mB = (Tlay == cB); idxB = np.nonzero(mB)[0]
        for cC, _, _ in lay:
            if cC >= cB: continue
            idxC = np.nonzero(Tlay == cC)[0]; lim = TAU * (cB - cC) ** 2
            D2 = ((Ylay[idxC][:, None, :] - Ylay[idxB][None, :, :]) ** 2).sum(2); CB = sp.csr_matrix((D2 < lim - 1e-9).astype(float))
            AC = Rl[:, idxC]; via = (AC @ CB).tocoo()                   # A → C → B
            viaset = set(zip(via.row.tolist(), idxB[via.col].tolist()))
            sel = np.nonzero(mB[rows_ev])[0]
            for q in sel:
                if (int(cols_lab[q]), int(rows_ev[q])) in viaset: keep[q] = False
    print('связи: оставлено %d из %d отношений' % (keep.sum(), len(keep)), flush=True)
    rows_ev, cols_lab, dy, ct = rows_ev[keep], cols_lab[keep], dy[keep], ct[keep]
if os.environ.get('CENTER'):                      # §35: место события слоя — среднее связанных с ним меток среза ⇒ Σ_i G_ij = 0, постоянная мода — точный нуль
    deg1 = np.bincount(rows_ev, minlength=n1).astype(float); Yc = np.zeros((n1, 6))
    np.add.at(Yc, rows_ev, Y0[cols_lab]); Yc = Yc / np.maximum(deg1, 1)[:, None]; dy = Yc[rows_ev] - Y0[cols_lab]
    print('CENTER: место события слоя = среднее его меток среза; |Yc − Y|: среднее %.3f, макс %.3f' % (np.linalg.norm(Yc - Ylay, axis=1).mean(), np.linalg.norm(Yc - Ylay, axis=1).max()), flush=True)
nnz_est = int((np.abs(dy) > 1e-12).sum()) * 64
if nnz_est > int(os.environ.get("NNZMAX", "160000000")): raise SystemExit('слишком много ненулевых (%d) — уменьшите CMAX или включите LINKS=1' % nnz_est)
deg0 = np.bincount(cols_lab, minlength=n0); nz_ax = (np.abs(dy) > 1e-9).sum(1)
print('отношений %d (на метку среза: среднее %.1f, мин %d, макс %d; меток среза без партнёра %d); по слоям: %s; меняют осей: %s; |Δy|: %s' % (
    len(rows_ev), len(rows_ev) / n0, deg0.min(), deg0.max(), (deg0 == 0).sum(),
    '; '.join('c = %.3f: %d' % (cv, (ct == cv).sum()) for cv, _, _ in lay),
    ' '.join('%d:%d' % (k, (nz_ax == k).sum()) for k in range(7)),
    ' '.join('%.2f:%d' % (v, n) for v, n in zip(*np.unique(np.round(np.sqrt((dy ** 2).sum(1)), 2), return_counts=True)))), flush=True)
G6, _ = gammas(6); G6 = [np.array(g, complex) for g in G6]; d = G6[0].shape[0]
g7 = np.eye(d, dtype=complex)
for g in G6: g7 = g7 @ g
g7 = g7 * (1j ** 3); g7 = g7 / np.sqrt(np.abs((g7 @ g7)[0, 0]))
bi, bj = np.meshgrid(np.arange(d), np.arange(d), indexing='ij'); bi = bi.ravel(); bj = bj.ravel()
wgt = ct ** (-PW); RR = []; CC = []; VV = []
for a in range(6):
    m = np.abs(dy[:, a]) > 1e-12
    if not m.any(): continue
    RR.append((rows_ev[m][:, None] * d + bi[None, :]).ravel()); CC.append((cols_lab[m][:, None] * d + bj[None, :]).ravel())
    VV.append(((dy[m, a] * wgt[m])[:, None] * G6[a].ravel()[None, :]).ravel())
G = sp.csr_matrix((np.concatenate(VV), (np.concatenate(RR), np.concatenate(CC))), shape=(n1 * d, n0 * d))
print('G: %d × %d, ненулевых %d   %.0f с' % (G.shape[0], G.shape[1], G.nnz, time.time() - T0), flush=True)
# повороты на 90° в трёх плоскостях: метки (срез / слой с временем) и спинор; знак — чтобы G коммутировал
def rotY(Y, j): Z = Y.copy(); Z[:, 2*j], Z[:, 2*j+1] = -Y[:, 2*j+1], Y[:, 2*j]; return Z
key0 = {tuple(np.round(v, 9)): i for i, v in enumerate(Y0)}; p0 = [np.array([key0[tuple(np.round(v, 9))] for v in rotY(Y0, j)]) for j in range(3)]
keyL = {tuple(np.round(np.r_[t, y], 9)): i for i, (t, y) in enumerate(zip(Tlay, Ylay))}
p1 = [np.array([keyL[tuple(np.round(np.r_[t, y], 9))] for t, y in zip(Tlay, rotY(Ylay, j))]) for j in range(3)]
RS = []; RL = []; SS = []
for j in range(3):
    a, b = 2*j, 2*j+1; best = None
    for sg in (1, -1):
        S = (np.eye(d) + sg * G6[a] @ G6[b]) / np.sqrt(2)
        P0 = sp.csr_matrix((np.ones(n0), (p0[j], np.arange(n0))), shape=(n0, n0)); P1 = sp.csr_matrix((np.ones(n1), (p1[j], np.arange(n1))), shape=(n1, n1))
        R0 = sp.kron(P0, sp.csr_matrix(S)).tocsr(); R1 = sp.kron(P1, sp.csr_matrix(S)).tocsr()
        x = np.random.default_rng(3).normal(size=n0 * d); cm = np.linalg.norm(R1 @ (G @ x) - G @ (R0 @ x)) / np.linalg.norm(G @ x)
        if best is None or cm < best[0]: best = (cm, R0, R1, S)
    RS.append(best[1]); RL.append(best[2]); SS.append(best[3]); print('поворот %d: G коммутирует до %.1e' % (j, best[0]), flush=True)
def sector_basis(Rl, nlab, maps):
    seen = np.zeros(nlab, bool); cols = {}; rng = np.random.default_rng(11); cf = rng.normal(size=3) + 1j * rng.normal(size=3)
    for i in range(nlab):
        if seen[i]: continue
        orb = {i}; fr = [i]
        while fr:
            x = fr.pop()
            for mp in maps:
                y_ = int(mp[x])
                if y_ not in orb: orb.add(y_); fr.append(y_)
        orb = sorted(orb); seen[orb] = True; idx = np.array([[s_ * d + t for t in range(d)] for s_ in orb]).ravel(); pos = {e: q for q, e in enumerate(orb)}
        Rloc = []
        for j in range(3):                                   # R_j на орбите = P_j(орбита) ⊗ S_j — без выборки из большой разреженной матрицы
            Pm = np.zeros((len(orb), len(orb))); Pm[[pos[int(maps[j][e])] for e in orb], range(len(orb))] = 1.0; Rloc.append(np.kron(Pm, SS[j]))
        A = sum(cf[j] * Rloc[j] for j in range(3)); ev, U = la.eig(A); grp = {}
        for q in range(U.shape[1]):
            u = U[:, q]; kk = tuple(int(np.round(np.angle(u.conj() @ Rloc[j] @ u / (u.conj() @ u)) / (np.pi / 4))) % 8 for j in range(3)); grp.setdefault(kk, []).append(u)
        for kk, us in grp.items():
            Qo, Ro = np.linalg.qr(np.array(us).T); rk = int((np.abs(np.diag(Ro)) > 1e-9).sum())
            for q in range(rk): cols.setdefault(kk, []).append((idx, Qo[:, q]))
    B = {}
    for kk, lst in cols.items():
        R_ = np.concatenate([x[0] for x in lst]); C_ = np.concatenate([np.full(len(x[0]), ci) for ci, x in enumerate(lst)]); V_ = np.concatenate([x[1] for x in lst])
        B[kk] = sp.csr_matrix((V_, (R_, C_)), shape=(nlab * d, len(lst)))
    return B
B0 = sector_basis(RS, n0, p0); B1 = sector_basis(RL, n1, p1)
print('секторов: срез %d (размеры %d … %d), слой %d (%d … %d)   %.0f с' % (len(B0), min(b.shape[1] for b in B0.values()), max(b.shape[1] for b in B0.values()), len(B1), min(b.shape[1] for b in B1.values()), max(b.shape[1] for b in B1.values()), time.time() - T0), flush=True)
def spec_j(kk):
    s_ = [j for j in range(3) if kk[j] in (3, 5)]; return s_[0] if len(s_) == 1 else (-1 if not s_ else 9)
G7_0 = sp.kron(sp.identity(n0), sp.csr_matrix(g7)).tocsr(); ab = np.abs(Y0); ab_ = ab
vert = (np.abs(ab - TAU) < 1e-6).all(1); edge = ((np.abs(ab - TAU) < 1e-6).sum(1) == 5) & ((ab < 1e-6).sum(1) == 1)
pock = ((np.abs(ab - TAU) < 1e-6) | (ab < 1e-6)).all(1) & ~vert & ~edge          # прочие ямки (n_τ ≤ 4)
HOMES = None
has1 = (np.abs(ab - 1) < 1e-6).any(1); hasi = (np.abs(ab - 1 / TAU) < 1e-6).any(1)
allsv = []; res = []; forced_tot = 0; extra_tot = 0; zero_cols_tot = 0; nz_lab = (deg0 == 0).sum() * d
zcol = np.array((np.abs(G).sum(0) < 1e-12)).ravel().reshape(n0, d).all(1)
only0 = np.array([bool((np.abs(dy[cols_lab == i]).max() < 1e-9)) for i in range(n0)])
print('столбцы G, нулевые целиком: меток %d (из них все отношения с Δy = 0: %d); по типам (n_τ, n_1, n_τ⁻¹, n_0) нулевых меток: %s' % (zcol.sum(), (zcol & only0).sum(), ' '.join('%s:%d' % (k, v) for k, v in __import__('collections').Counter(tuple(int(x) for x in t) for t in np.c_[(np.abs(ab_ - TAU) < 1e-6).sum(1), (np.abs(ab_ - 1) < 1e-6).sum(1), (np.abs(ab_ - 1/TAU) < 1e-6).sum(1), (ab_ < 1e-6).sum(1)][zcol]).items())), flush=True)
for kk, b0 in B0.items():
    d0 = b0.shape[1]
    if kk not in B1: forced_tot += d0; res.append((kk, d0, 0, 0.0, 0.0, None)); continue
    Gs = (B1[kk].conj().T @ (G @ b0)).toarray(); d1 = Gs.shape[0]
    U_, s_, Vh = la.svd(Gs, full_matrices=True); forced = max(0, d0 - d1); forced_tot += forced
    s_full = np.zeros(d0); s_full[:len(s_)] = s_; o = np.argsort(s_full); zer = int((s_full < 1e-9).sum()); extra = max(0, zer - forced); extra_tot += extra
    allsv += list(s_full[s_full > 1e-9])
    if os.environ.get('HOMES'):
        hw = np.zeros((d0, 5)); c7v = np.zeros(d0); VhH = Vh.conj().T
        for c0_ in range(0, d0, 96):                                  # кусками по столбцам — память
            Vc = np.asarray(b0 @ VhH[:, c0_:c0_ + 96]); P_ = (np.abs(Vc.reshape(n0, d, -1)) ** 2).sum(1)
            hw[c0_:c0_ + 96] = np.stack([P_[vert].sum(0), P_[edge].sum(0), P_[pock].sum(0), P_[has1 & ~hasi].sum(0), P_[hasi].sum(0)], 1)
            c7v[c0_:c0_ + 96] = np.real(np.einsum('ij,ij->j', Vc.conj(), G7_0 @ Vc))
        HOMES = (np.r_[HOMES[0], s_full], np.r_[HOMES[1], hw], np.r_[HOMES[2], c7v], np.r_[HOMES[3], np.full(d0, spec_j(kk))]) if HOMES is not None else (s_full, hw, c7v, np.full(d0, spec_j(kk)))
    onz = [q for q in o if s_full[q] > 1e-9][:8]
    for q in onz:
        v = b0 @ Vh.conj().T[:, q]; c7 = float(np.real(v.conj() @ (G7_0 @ v))); p = (np.abs(v.reshape(n0, d)) ** 2).sum(1)
        res.append((kk, d0, d1, s_full[q], c7, (p[vert].sum(), p[edge].sum(), p[has1 & ~hasi].sum(), p[hasi].sum())))
    zc = int((np.abs(Gs).sum(0) < 1e-12).sum()); zero_cols_tot += zc
allsv = np.sort(np.array(allsv)); med = np.median(allsv)
print('нулевых столбцов G в секторах (суммарно): %d' % zero_cols_tot, flush=True)
if HOMES is not None:
    sv_, hw_, c7_, sj_ = HOMES; np.savez(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'work', 'order16_homes_C%s_L%s_X%s_F%s.npz' % (os.environ.get('CMAX', '1.0'), os.environ.get('LINKS', '0'), os.environ.get('CENTER', '0'), os.environ.get('FIRSTHOP', '0'))), s=sv_, homes=hw_, g7=c7_, spec=sj_)
    med_ = np.median(sv_[sv_ > 1e-9]); bands = [(0, 1e-9), (1e-9, 0.02), (0.02, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.5), (0.5, 1.0), (1.0, 10.0)]
    print('спектр по домам (доля веса: вершины / рёбра / прочие ямки / стена / обод; ⟨|Γ₇|⟩) в полосах s/медиана:', flush=True)
    for lo_, hi_ in bands:
        m_ = (sv_ / med_ >= lo_) & (sv_ / med_ < hi_) if lo_ > 0 else (sv_ <= 1e-9)
        if m_.sum() == 0: continue
        hm = hw_[m_].mean(0); print('   [%g, %g): %5d состояний: %.2f / %.2f / %.2f / %.2f / %.2f; ⟨|Γ₇|⟩ = %.2f' % (lo_, hi_, m_.sum(), *hm, np.abs(c7_[m_]).mean()), flush=True)
    for nm, mk in (('вершины', 0), ('рёбра', 1), ('прочие ямки', 2)):
        w_ = hw_[:, mk]; tot = w_.sum(); cum = np.cumsum(w_[np.argsort(sv_)]) / tot; ss = np.sort(sv_)
        q_ = [ss[np.searchsorted(cum, f)] for f in (0.25, 0.5, 0.75)]
        print('   вес дома «%s» (всего %.0f состояний): медианное s = %.4f (%.3f мед.), квартили %.4f … %.4f' % (nm, tot, q_[1], q_[1] / med_, q_[0], q_[2]), flush=True)
vals, cnts = np.unique(np.round(allsv[:400], 4), return_counts=True)
print('низшие ненулевые с кратностями: %s' % ' '.join('%.4f×%d' % (v, n) for v, n in list(zip(vals, cnts))[:40]), flush=True)
print('кинематика: вынужденных нулей (dim_срез − dim_слой по секторам) %d, из них от меток без партнёра %d; лишних точных нулей %d; ненулевых сингулярных чисел %d, медиана %.3f, квантили 1/5/10/25 %%: %.4f %.4f %.4f %.4f; наименьшие ненулевые: %s' % (
    forced_tot, nz_lab, extra_tot, len(allsv), med, *np.quantile(allsv, [0.01, 0.05, 0.10, 0.25]), ' '.join('%.4f' % x for x in allsv[:12])), flush=True)
h, edges = np.histogram(allsv / med, bins=[0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2, 5])
print('гистограмма s/медиана по корзинам %s: %s' % (' '.join('%g' % x for x in edges), ' '.join('%d' % x for x in h)), flush=True)
low = sorted([r_ for r_ in res if r_[5] is not None and r_[3] > 1e-9], key=lambda r_: r_[3])[:48]
print('низшие ненулевые сингулярные числа (сектор | вид | Γ₇ | дома: вершины/рёбра/стена/обод):', flush=True)
for kk, d0, d1, s_, c7, hm in low:
    print('   s = %.4f (%.3f мед.)  %s  вид %2d  Γ₇ %+.2f  %.2f/%.2f/%.2f/%.2f' % (s_, s_ / med, ''.join(map(str, kk)), spec_j(kk), c7, *hm), flush=True)
zl = [r_ for r_ in res if r_[5] is not None and r_[3] <= 1e-9]
if zl:
    from collections import Counter
    print('точные нули (включая вынужденные) по видам: %s; Γ₇ средняя %+.2f; дома в среднем: вершины %.2f, рёбра %.2f, стена %.2f, обод %.2f' % (
        dict(Counter(spec_j(r_[0]) for r_ in zl)), np.mean([r_[4] for r_ in zl]), *np.mean([r_[5] for r_ in zl], 0)), flush=True)
print('готово   %.0f с' % (time.time() - T0), flush=True)

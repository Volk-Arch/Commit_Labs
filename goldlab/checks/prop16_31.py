"""Пропагатор порядка в модели 1 + 6 (разбор 26 окт., §11 п. 3): сумма по цепочкам СВЯЗЕЙ полного порядка (все времена 0 ≤ c ≤ T) с правилом §35
(значение в событии = среднее по его предшественникам) — без слоёв по руке, без CMAX, без Вильсона и без M. Соглашения ядра: форма τc² − |Δy|², тень времени c′/√τ,
окно (c′)²/τ + |y′|² < R²; событие = (время c из Z[τ] с (c′)²/τ < R², метка самодуального куба, присутствующая в это время).
Два правила, какие предшественники считаются (RULE):
  near (по умолчанию) — «ближайший тонкий слой по порядку»: у события B — его нить (последнее присутствие той же метки) и тонкие отношения A → B (Δy ≠ 0) с наименьшим Δc,
         не обходимые через нить B (A ≺ (y_B, c_prev) ≺ B); это §35 «ближайший слой, все отношения», где слой выбирает сам порядок (у каждой метки свой — лестница ожидания);
  all  — все покрывающие отношения порядка (A ≺ B без C между), считаются точно по слоям времени (контроль: нелокально — весь дискретный световой конус).
Распространение: ψ(B) = среднее ψ(A) по предшественникам (постоянная мода — точное решение; это «центрирование» §35, оно же правило `prop.py`).
Чтение (64 сектора поворотов на 90°, скалярное поле): K(0 → c) по сингулярным числам в золотые времена c = τ^m — эффективные скорости спада
λ = −ln(σ(τ^{m+1})/σ(τ^m))/(τ^{m+1} − τ^m) (у диффузии по тонкому кубу λ ∝ масса² моды Калуцы — Клейна); дома медленных мод (вершины / рёбра / ямки / стена / обод);
кривые «удержания» по классам меток (источник — индикатор класса) и амплитуда «остаться на своей метке» K(y → y, c) по классам.
Запуск из goldlab: PYTHONUTF8=1 python checks/prop16_31.py   [T=30 — горизонт; RULE=near|all; DCMAX=8.5 — дальше связей нет (проверяется); SAVE=1]"""
import os, sys, math, time, collections, numpy as np, scipy.linalg as la, scipy.sparse as sp
_S = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'goldlab', 'scripts')); sys.path.insert(0, _S)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')))
from k10_31 import thin_set_r, r_of_rho
T0 = time.time(); TAU = (1 + 5 ** 0.5) / 2; TAU_ = (1 - 5 ** 0.5) / 2
R = r_of_rho(0.24); R2 = R * R; T = float(os.environ.get('T', '30')); DCMAX = float(os.environ.get('DCMAX', '8.5')); RULE = os.environ.get('RULE', 'near')
WORK = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'work')
# ---- времена: c = a + bτ ≥ 0, (c′)²/τ < R² ----
tv = sorted({(round(a + b * TAU, 9), round(a + b * TAU_, 9)) for a in range(-80, 140) for b in range(0, 60) if -1e-9 <= a + b * TAU <= T + 1e-9 and (a + b * TAU_) ** 2 / TAU < R2 - 1e-12})
C = np.array([t[0] for t in tv]); CP = np.array([t[1] for t in tv]); nt = len(C)
_, cA, cAp, I0, w0 = thin_set_r(R); Y = cA[I0]; Q = (cAp[I0] ** 2).sum(1); n = len(Y)
pres = Q[None, :] < R2 - CP[:, None] ** 2 / TAU - 1e-12                       # nt × n
labs = [np.nonzero(pres[t])[0] for t in range(nt)]; nloc = np.array([len(l) for l in labs])
posl = np.full((nt, n), -1);
for t in range(nt): posl[t, labs[t]] = np.arange(nloc[t])
D2 = ((Y[:, None, :] - Y[None, :, :]) ** 2).sum(2).astype(np.float32)
gold = [m for m in range(1, 12) if TAU ** m <= T + 1e-9]; gslice = [int(np.argmin(np.abs(C - TAU ** m))) for m in gold]
assert all(abs(C[s] - TAU ** m) < 1e-6 for s, m in zip(gslice, gold)) and nloc[0] == n
print('R = %.4f; меток %d; времён %d на [0, %g] (шаги: %s); правило %s; золотые времена τ^m: %s' % (R, n, nt, T, ' '.join('%.3f:%d' % (v, k) for v, k in zip(*np.unique(np.round(np.diff(C), 3), return_counts=True))),
      RULE, ' '.join('%.3f(%d меток)' % (C[s], nloc[s]) for s in gslice)), flush=True)
# ---- классы меток ----
ab = np.abs(Y); ntau = (np.abs(ab - TAU) < 1e-6).sum(1); n1 = (np.abs(ab - 1) < 1e-6).sum(1); ni = (np.abs(ab - 1 / TAU) < 1e-6).sum(1); n0_ = (ab < 1e-6).sum(1)
pock = (n1 == 0) & (ni == 0)
CLS = collections.OrderedDict([('вершины', ntau == 6), ('рёбра', (ntau == 5) & pock), ('ямки n_τ=3–4', pock & (ntau >= 3) & (ntau <= 4)), ('ямки n_τ≤2', pock & (ntau <= 2)),
                               ('стена', (n1 >= 1) & (ni == 0)), ('обод', ni >= 1)])
cls_of = np.full(n, -1)
for k_, (nm, m_) in enumerate(CLS.items()): cls_of[m_] = k_
assert (cls_of >= 0).all()
print('классы: %s; доля времён присутствия: %s' % (' '.join('%s:%d' % (nm, m_.sum()) for nm, m_ in CLS.items()), ' '.join('%.2f' % pres[:, m_].mean() for m_ in CLS.values())), flush=True)
def rel(t0, t1):
    dc = C[t1] - C[t0]; return D2[np.ix_(labs[t0], labs[t1])] < TAU * dc * dc - 1e-9
# ---- связи ----
LINKS = {}; layer_dc = np.full((nt, n), np.nan); npred_thin = np.zeros((nt, n)); has_thread = np.zeros((nt, n), bool)
if RULE == 'all':
    nrel_tot = 0; nlink_tot = 0; maxdc_link = 0.0; band = collections.Counter()
    for t1 in range(1, nt):
        for t0 in range(t1 - 1, -1, -1):
            dc = C[t1] - C[t0]
            if dc > DCMAX + 1e-9: break
            R01 = rel(t0, t1); nrel_tot += int(R01.sum()); cov = np.zeros(R01.shape, bool)
            for t2 in range(t0 + 1, t1):
                Lk = LINKS.get((t2, t1))
                if Lk is None or Lk.nnz == 0: continue
                R02 = rel(t0, t2).astype(np.float32); cov |= np.asarray((Lk.T @ R02.T).T) > 0.5
            L01 = R01 & ~cov; LINKS[(t0, t1)] = sp.csr_matrix(L01.astype(np.float32)); nl = int(L01.sum()); nlink_tot += nl
            if nl: maxdc_link = max(maxdc_link, dc); band[round(dc, 3)] += nl
        if t1 % 10 == 0: print('   связи до слоя %d (c = %.3f): %d из %d отношений   %.0f с' % (t1, C[t1], nlink_tot, nrel_tot, time.time() - T0), flush=True)
    print('связей %d из %d отношений (Δc ≤ %g); наибольший Δc связи %.3f (если ≈ DCMAX — увеличить DCMAX); по Δc: %s   %.0f с' % (
        nlink_tot, nrel_tot, DCMAX, maxdc_link, ' '.join('%.3f:%d' % (k, v) for k, v in sorted(band.items())), time.time() - T0), flush=True)
else:
    prev_t = np.full((nt, n), -1)
    for t in range(1, nt): prev_t[t] = np.where(pres[t - 1], t - 1, prev_t[t - 1])
    for t1 in range(1, nt):
        L1 = labs[t1]; n1_ = len(L1); pt = prev_t[t1][L1]; found = np.zeros(n1_, bool); keep = collections.defaultdict(lambda: ([], []))
        for tp in np.unique(pt[pt >= 0]):                                    # нить: последнее присутствие той же метки
            cols = np.nonzero(pt == tp)[0]; keep[int(tp)][0].extend(posl[tp, L1[cols]].tolist()); keep[int(tp)][1].extend(cols.tolist()); has_thread[t1, L1[cols]] = True
        for t0 in range(t1 - 1, -1, -1):
            dc = C[t1] - C[t0]
            if dc > DCMAX + 1e-9 or found.all(): break
            new = rel(t0, t1) & (D2[np.ix_(labs[t0], L1)] > 1e-9)             # тонкие отношения A → B
            for tp in np.unique(pt):
                if tp <= t0: continue
                cols = np.nonzero(pt == tp)[0]; Rp = rel(t0, tp); new[:, cols] &= ~Rp[:, posl[tp, L1[cols]]]   # обход через нить B: A ≺ (y_B, c_p) ≺ B
            new[:, found] = False; anyn = new.any(0)
            if anyn.any():
                rr, cc = np.nonzero(new); keep[t0][0].extend(rr.tolist()); keep[t0][1].extend(cc.tolist())
                layer_dc[t1, L1[anyn]] = dc; npred_thin[t1, L1[anyn]] = new.sum(0)[anyn]; found |= anyn
        for t0, (rr, cc) in keep.items():
            LINKS[(t0, t1)] = sp.csr_matrix((np.ones(len(rr), np.float32), (np.array(rr), np.array(cc))), shape=(nloc[t0], n1_))
        if not found.all(): print('   слой %d (c = %.3f): без тонкого слоя %d событий (Δc > DCMAX?)' % (t1, C[t1], (~found).sum()), flush=True)
    print('правило near: событий %d; тонких предшественников на событие (по классам, среднее): %s; первый тонкий слой Δc (по классам: распределение среди событий c ≥ τ): ' % (
        int(nloc[1:].sum()), ' '.join('%.1f' % npred_thin[1:, m_][pres[1:, m_]].mean() for m_ in CLS.values())), flush=True)
    late = C >= TAU - 1e-9
    for nm, m_ in CLS.items():
        v = layer_dc[late][:, m_][pres[late][:, m_]]; fv, fc = np.unique(np.round(v, 3), return_counts=True)
        print('   %-14s %s' % (nm, ' '.join('%.3f:%d' % (a_, b_) for a_, b_ in zip(fv, fc))), flush=True)
    print('   %.0f с' % (time.time() - T0), flush=True)
indeg = [None] + [sum(LINKS[(t0, t1)].sum(0).A1 for t0 in range(t1) if (t0, t1) in LINKS) for t1 in range(1, nt)]
assert all((d > 0).all() for d in indeg[1:]), 'событие без предшественников'
# перепись исходящих от среза c = 0 по классам
first_hop = np.full(n, np.inf); thin_out = np.zeros(n); thread_out = np.zeros(n)
for t1 in range(1, nt):
    if (0, t1) not in LINKS: continue
    Lk = LINKS[(0, t1)].tocoo(); src = labs[0][Lk.row]; dst = labs[t1][Lk.col]; thin = src != dst
    np.add.at(thin_out, src[thin], 1); np.add.at(thread_out, src[~thin], 1)
    fh = np.full(n, np.inf); fh[src[thin]] = C[t1]; first_hop = np.minimum(first_hop, fh)
print('исходящие от среза c = 0 по классам (среднее тонких / нитевых на метку; первый тонкий прыжок — распределение Δc):', flush=True)
for nm, m_ in CLS.items():
    fv, fc = np.unique(np.round(first_hop[m_], 3), return_counts=True)
    print('   %-14s %.2f / %.2f; первый прыжок: %s' % (nm, thin_out[m_].mean(), thread_out[m_].mean(), ' '.join('%.3f:%d' % (v, k) for v, k in zip(fv, fc))), flush=True)
# ---- распространение: среднее по предшественникам ----
def propagate(S):
    psi = [None] * nt; psi[0] = np.asarray(S, dtype=np.complex64 if np.iscomplexobj(S) else np.float32)
    for t1 in range(1, nt):
        acc = None
        for t0 in range(t1 - 1, -1, -1):
            if C[t1] - C[t0] > DCMAX + 1e-9: break
            if (t0, t1) not in LINKS: continue
            v = LINKS[(t0, t1)].T @ psi[t0]; acc = v if acc is None else acc + v
        psi[t1] = acc / indeg[t1][:, None]
    return psi
S = np.stack([m_.astype(np.float32) for m_ in CLS.values()], 1); psi = propagate(S)
print('удержание: источник — индикатор класса; в золотые времена: среднее ψ на классе / среднее ψ на всех присутствующих / скорость спада избытка λ_X (1/c):', flush=True)
for k_, nm in enumerate(CLS):
    row = []
    for s in gslice:
        pl = labs[s]; mk = cls_of[pl] == k_; wX = psi[s][mk, k_].mean() if mk.any() else np.nan; mt = psi[s][:, k_].mean()
        ex0 = 1.0 - CLS[nm].mean(); ex = wX - mt; lam = -math.log(max(ex / ex0, 1e-12)) / C[s] if np.isfinite(ex) and ex > 0 else np.nan
        row.append('%.3f/%.3f/%.2f' % (wX, mt, lam))
    print('   %-14s %s' % (nm, '  '.join(row)), flush=True)
# ---- секторы поворотов (скаляр) ----
def rotY(Yv, j): Z = Yv.copy(); Z[:, 2*j], Z[:, 2*j+1] = -Yv[:, 2*j+1], Yv[:, 2*j]; return Z
key = {tuple(np.round(v, 9)): i for i, v in enumerate(Y)}; rl = [np.array([key[tuple(np.round(v, 9))] for v in rotY(Y, j)]) for j in range(3)]
seen = np.zeros(n, bool); ORBS = []
for i in range(n):
    if seen[i]: continue
    orb = {i}; fr = [i]
    while fr:
        x = fr.pop()
        for j in range(3):
            y_ = int(rl[j][x])
            if y_ not in orb: orb.add(y_); fr.append(y_)
    orb = sorted(orb); seen[orb] = True; ORBS.append(orb)
rng = np.random.default_rng(11); cf = rng.normal(size=3) + 1j * rng.normal(size=3); cols = {}
for orb in ORBS:
    pos = {e: q for q, e in enumerate(orb)}; Rloc = []
    for j in range(3):
        Pm = np.zeros((len(orb), len(orb))); Pm[[pos[int(rl[j][e])] for e in orb], range(len(orb))] = 1.0; Rloc.append(Pm)
    A = sum(cf[j] * Rloc[j] for j in range(3)); ev, U = la.eig(A); grp = {}
    for q in range(U.shape[1]):
        u = U[:, q]; kk = tuple(int(np.round(np.angle(u.conj() @ Rloc[j] @ u / (u.conj() @ u)) / (np.pi / 2))) % 4 for j in range(3)); grp.setdefault(kk, []).append(u)
    for kk, us in grp.items():
        Qo, Ro = np.linalg.qr(np.array(us).T); rk = int((np.abs(np.diag(Ro)) > 1e-9).sum())
        for q in range(rk): cols.setdefault(kk, []).append((np.array(orb), Qo[:, q]))
B = {}
for kk, lst in cols.items():
    M_ = np.zeros((n, len(lst)), complex)
    for ci, (idx, v) in enumerate(lst): M_[idx, ci] = v
    B[kk] = M_
print('орбит %d; секторов %d (размеры %d … %d, всего %d)   %.0f с' % (len(ORBS), len(B), min(b.shape[1] for b in B.values()), max(b.shape[1] for b in B.values()), sum(b.shape[1] for b in B.values()), time.time() - T0), flush=True)
# ---- спектр по секторам в золотые времена ----
stay = np.zeros((len(gslice), n)); SIG = {}; VEC = {}; NTOP = 6
for kk, Bk in B.items():
    psi = propagate(Bk); sig = []; vec = []
    for gi, s in enumerate(gslice):
        X = psi[s] * math.sqrt(n / nloc[s]); U_, s_, Vh = la.svd(X, full_matrices=False); sig.append(s_[:NTOP]); vec.append(Vh[:NTOP].conj().T)
        stay[gi, labs[s]] += np.real(np.einsum('ij,ij->i', psi[s], Bk[labs[s]].conj()))
    SIG[kk] = np.array(sig); VEC[kk] = vec
print('спектр посчитан по %d секторам   %.0f с' % (len(B), time.time() - T0), flush=True)
print('амплитуда остаться на своей метке K(y → y, c) по классам в золотые времена (%s):' % ' '.join('%.2f' % C[s] for s in gslice), flush=True)
for nm, m_ in CLS.items(): print('   %-14s %s' % (nm, ' '.join('%.4f' % stay[gi, m_].mean() for gi in range(len(gslice)))), flush=True)
recs = []
for kk, sg in SIG.items():
    for q in range(min(NTOP, sg.shape[1])):
        lam = [-math.log(max(sg[g + 1, q] / sg[g, q], 1e-300)) / (C[gslice[g + 1]] - C[gslice[g]]) for g in range(len(gslice) - 1)]
        v = VEC[kk][-1][:, q]; p = np.abs(B[kk] @ v) ** 2; p /= p.sum(); recs.append((sg[-1, q], kk, q, lam, [float(p[m_].sum()) for m_ in CLS.values()], sg[:, q]))
recs.sort(key=lambda r_: -r_[0])
print('медленные моды (σ в c = %.2f; сектор k; λ_eff между золотыми временами %s; дома %s):' % (C[gslice[-1]], ' '.join('%.1f→%.1f' % (C[gslice[g]], C[gslice[g + 1]]) for g in range(len(gslice) - 1)), '/'.join(CLS.keys())), flush=True)
for s_, kk, q, lam, hm, sgq in recs[:40]:
    print('   σ = %.4f  k=%s #%d  λ: %s  дома %s  σ(τ^m): %s' % (s_, ''.join(map(str, kk)), q, ' '.join('%.3f' % x for x in lam), '/'.join('%.2f' % x for x in hm), ' '.join('%.3f' % x for x in sgq)), flush=True)
if os.environ.get('SAVE'):
    os.makedirs(WORK, exist_ok=True)
    np.savez(os.path.join(WORK, 'prop16_%s_T%g.npz' % (RULE, T)), C=C, gslice=np.array(gslice), stay=stay, cls=cls_of, sig_keys=np.array([''.join(map(str, k)) for k in SIG]), sig=np.array([SIG[k] for k in SIG], dtype=object))
print('готово   %.0f с' % (time.time() - T0), flush=True)

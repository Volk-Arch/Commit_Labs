"""Запаздывающая функция Грина «одного правила» в модели 1 + 6 на ДЛИННОМ окне — по секторам (для основной сессии, журнал §200: iΔ и вакуум SJ
на окне T = 30 вместо 5.3). K(A → B) = w(τ_AB) для всех сравнимых пар A ≺ B (τ_AB² = τΔc² − |Δy|² — интервал по соглашениям ядра; w = J0(m·τ_AB), m = 0 → причинная
матрица; постоянная A_d опущена — на W₊ она только множитель); iΔ = i(K − Kᵀ); W₊ — положительная часть iΔ (вакуум SJ), W₋ = W₊ − iΔ.
Ключ. Повороты на 90° в трёх тонких плоскостях — точная симметрия порядка 1 + 6 (окно зависит только от тени q, интервал — от |Δy|²), а присутствие меток во времени
идёт целыми орбитами поворотов (q постоянна на орбите) ⇒ K, iΔ, W₊ блочно-диагональны по 64 секторам характеров; в секторе матрица событий ≈ N/64
(T = 30: N = 163 168 событий → ~2.5 тыс. на сектор), и плотный счёт (eigh) посилен за минуты. Блок (t0, t1) сектора k — подматрица
Ẑ_k(Δc) = B_k† (Z_Δc ∘ w) B_k по орбитам, присутствующим в t0 и t1; Ẑ считается один раз на каждое различное Δc = c1 − c0.
Восстановление в базисе событий (метка, время): iΔ = Σ_k B^ев_k V_k diag(λ_k) V_k† (B^ев_k)†, где B^ев_k — базис сектора по событиям (сохраняется компактно:
орбита и значения на ней для каждого столбца; столбцы присутствуют в момент t, если присутствует их орбита).
Выход: спектр iΔ по секторам; диагональ W₊ в базисе событий по классам меток (где вакуум «живёт»); дома старших собственных векторов;
work/green16_T{T}_m{M}.npz — λ по секторам, NVEC старших векторов, диагональ W₊ по (время, метка), базис и учёт событий.
FORM=core (по умолчанию) — соглашения ядра (форма τc² − |Δy|², тень c′/√τ); FORM=plain — соглашения `ovsj16_31` основной сессии (форма t² − |Δy|², окно t′² + |y′|² < R², времена |t′| < R).
PI=1 — отклик моря §200 по орбитам меток (как в `ovsj16_31`): Π_oo′ = Σ_{m<0, n>0} 2/(|λ_m| + |λ_n|) Re⟨m|P_o|n⟩⟨m|P_o′|n⟩* с ПОЛНЫМИ спектрами секторов
(⟨m|P_o|n⟩ = U_o,m† U_o,n по строкам сектора, лежащим на орбите o — базис сектора орбитный, события орбиты не смешиваются с другими); моды Π с нормировкой
на число событий орбиты (Dh = 1/√n_o, eigh(Dh Π Dh)), доли по классам основной сессии (вершины / сер. рёбер / стена = ровно одна ±1 / обод / прочее) и по 19 типам.
Запуск из goldlab: PYTHONUTF8=1 python checks/green16_31.py   [T=30; M=0 — масса в J0; NVEC=48; SAVE=1; FORM=plain PI=1 — для сравнения с §200]"""
import os, sys, math, time, collections, numpy as np, scipy.linalg as la
from scipy.special import j0
_S = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'goldlab', 'scripts')); sys.path.insert(0, _S)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')))
from k10_31 import thin_set_r, r_of_rho
T0 = time.time(); TAU = (1 + 5 ** 0.5) / 2; TAU_ = (1 - 5 ** 0.5) / 2
R = r_of_rho(0.24); R2 = R * R; T = float(os.environ.get('T', '30')); M = float(os.environ.get('M', '0')); NVEC = int(os.environ.get('NVEC', '48'))
FORM = os.environ.get('FORM', 'core'); PI = bool(os.environ.get('PI')); TF = TAU if FORM == 'core' else 1.0          # форма: TF·Δc² − |Δy|²; тень времени c′²/TF
PREC = os.environ.get('PREC', '32'); CT = np.complex64 if PREC == '32' else np.complex128; FT = np.float32 if PREC == '32' else np.float64   # точность Ẑ (PREC=64 — контроль)
CUTSPEC = [(('abs', float(x[1:])) if x.startswith('a') else ('rel', float(x))) for x in os.environ.get('CUTS', '1e-6').split(',')]        # обрезки ядра iΔ для Π: '1e-6' — |λ| > 1e-6·max|λ| сектора (как в ovsj16_31), 'a0.004' — абсолютная |λ| > 0.004
PIMID = bool(os.environ.get('PIMID')); SMALL = int(os.environ.get('SMALL', '0'))                                                            # PIMID=1 — Π по событиям середины окна t ∈ [T/4, 3T/4]; SMALL=20 — 20 мод iΔ с наименьшими |λ|
ENERGY = bool(os.environ.get('ENERGY')); AVALS = [float(x) for x in os.environ.get('AVALS', '0.01,0.03,0.1,0.3,1').split(',')]             # ENERGY=1 — E(a) = −½Σ|λ(iΔ + a·med_k·Φ)|, Φ — индикатор класса / постоянная, a в единицах медианы |λ| сектора
CLSN = ('вершины', 'сер.рёбер', 'стена', 'обод', 'прочее')
def cutname(kd, v): return ('|λ| > %g·max' % v) if kd == 'rel' else ('|λ| > %g' % v)
WORK = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'work')
# ---- порядок 1 + 6: времена, метки, присутствие ----
tv = sorted({(round(a + b * TAU, 9), round(a + b * TAU_, 9), a, b) for a in range(-80, 140) for b in range(0, 60) if -1e-9 <= a + b * TAU <= T + 1e-9 and (a + b * TAU_) ** 2 / TF < R2 - 1e-12})
C = np.array([t[0] for t in tv]); CP = np.array([t[1] for t in tv]); TA = np.array([t[2] for t in tv]); TB = np.array([t[3] for t in tv]); nt = len(C); WIN = R2 - CP ** 2 / TF
_, cA, cAp, I0, w0 = thin_set_r(R); Y = cA[I0]; Q = (cAp[I0] ** 2).sum(1); n = len(Y)
# точная арифметика интервалов в Z[τ]: координаты и времена — пары целых (p, q) ↔ p + qτ; (p + qτ)² = (p² + q²) + (2pq + q²)τ
_VALS = [(0.0, (0, 0)), (1.0, (1, 0)), (-1.0, (-1, 0)), (TAU, (0, 1)), (-TAU, (0, -1)), (1 / TAU, (-1, 1)), (-1 / TAU, (1, -1))]
YP = np.zeros((n, 6), np.int64); YQ = np.zeros((n, 6), np.int64)
for v_, (p_, q_) in _VALS:
    m_ = np.abs(Y - v_) < 1e-6; YP[m_] = p_; YQ[m_] = q_
assert np.allclose(YP + YQ * TAU, Y, atol=1e-6)
PY = np.zeros((n, n), np.int64); QY = np.zeros((n, n), np.int64)                            # |Δy|² = PY + QY·τ
for a_ in range(6):
    dp = YP[:, a_][:, None] - YP[:, a_][None, :]; dq = YQ[:, a_][:, None] - YQ[:, a_][None, :]; PY += dp * dp + dq * dq; QY += 2 * dp * dq + dq * dq
def interval2(da, db):
    """TF·Δc² − |Δy|² как float64 из точных (p, q) целых; Δc = da + db·τ."""
    pt, qt = da * da + db * db, 2 * da * db + db * db
    if FORM == 'core': pt, qt = qt, pt + qt                                                   # τ·(pt + qt·τ) = qt + (pt + qt)·τ
    return (pt - PY) + (qt - QY) * TAU
pres = Q[None, :] < WIN[:, None] - 1e-12; nloc = pres.sum(1); N = int(nloc.sum())
ab = np.abs(Y); ntau = (np.abs(ab - TAU) < 1e-6).sum(1); n1 = (np.abs(ab - 1) < 1e-6).sum(1); ni = (np.abs(ab - 1 / TAU) < 1e-6).sum(1); pock = (n1 == 0) & (ni == 0)
CLS = collections.OrderedDict([('вершины', ntau == 6), ('рёбра', (ntau == 5) & pock), ('ямки n_τ=3–4', pock & (ntau >= 3) & (ntau <= 4)), ('ямки n_τ≤2', pock & (ntau <= 2)),
                               ('стена', (n1 >= 1) & (ni == 0)), ('обод', ni >= 1)])
print('R = %.4f; форма %s; меток %d; времён %d на [0, %g]; событий %d; m = %g' % (R, FORM, n, nt, T, N, M), flush=True)
# типы и классы основной сессии (ovsj16_31 / ovsj16s6_31)
n0c = (ab < 1e-6).sum(1); TYP = np.stack([n0c, ni, n1, ntau], 1); types = sorted(set(map(tuple, TYP))); tid = {t_: i for i, t_ in enumerate(types)}; lab_typ = np.array([tid[tuple(r_)] for r_ in TYP])
def cls_main(t_):
    n0_, ni_, n1_, nt_ = t_
    return 'вершины' if nt_ == 6 else ('сер.рёбер' if (n0_ == 1 and nt_ == 5) else ('обод' if ni_ > 0 else ('стена' if n1_ == 1 else 'прочее')))
tcls = [cls_main(t_) for t_ in types]
# ---- орбиты поворотов и базис 64 секторов (скаляр) ----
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
    orb = sorted(orb); seen[orb] = True; ORBS.append(np.array(orb))
norb = len(ORBS); qorb = np.array([Q[o[0]] for o in ORBS]); pres_orb = qorb[None, :] < WIN[:, None] - 1e-12
rng = np.random.default_rng(11); cf = rng.normal(size=3) + 1j * rng.normal(size=3); cols = collections.defaultdict(list)   # kk -> [(orbit, vector)]
for oi, orb in enumerate(ORBS):
    pos = {e: q for q, e in enumerate(orb)}; Rloc = []
    for j in range(3):
        Pm = np.zeros((len(orb), len(orb))); Pm[[pos[int(rl[j][e])] for e in orb], range(len(orb))] = 1.0; Rloc.append(Pm)
    A = sum(cf[j] * Rloc[j] for j in range(3)); ev, U = la.eig(A); grp = {}
    for q in range(U.shape[1]):
        u = U[:, q]; kk = tuple(int(np.round(np.angle(u.conj() @ Rloc[j] @ u / (u.conj() @ u)) / (np.pi / 2))) % 4 for j in range(3)); grp.setdefault(kk, []).append(u)
    for kk, us in grp.items():
        Qo, Ro = np.linalg.qr(np.array(us).T); rk = int((np.abs(np.diag(Ro)) > 1e-9).sum())
        for q in range(rk): cols[kk].append((oi, Qo[:, q]))
KEYS = sorted(cols); B = {}; corb = {}
for kk in KEYS:
    lst = cols[kk]; Mx = np.zeros((n, len(lst)), CT)
    for ci, (oi, v) in enumerate(lst): Mx[ORBS[oi], ci] = v
    B[kk] = Mx; corb[kk] = np.array([oi for oi, _ in lst])
Ball = np.concatenate([B[kk] for kk in KEYS], 1); kk_off = np.cumsum([0] + [B[kk].shape[1] for kk in KEYS])
print('орбит %d; секторов %d (столбцов %d … %d)   %.0f с' % (norb, len(KEYS), min(B[k].shape[1] for k in KEYS), max(B[k].shape[1] for k in KEYS), time.time() - T0), flush=True)
# события по секторам: столбец присутствует в t, если присутствует его орбита
evc = {kk: [np.nonzero(pres_orb[t, corb[kk]])[0] for t in range(nt)] for kk in KEYS}
off = {kk: np.cumsum([0] + [len(e) for e in evc[kk]]) for kk in KEYS}; NK = {kk: int(off[kk][-1]) for kk in KEYS}
assert sum(NK.values()) == N, (sum(NK.values()), N)
# ---- Ẑ_k(Δc) для всех различных Δc ----
pairs = collections.defaultdict(list)
for t0 in range(nt):
    for t1 in range(t0 + 1, nt): pairs[(int(TA[t1] - TA[t0]), int(TB[t1] - TB[t0]))].append((t0, t1))
DCS = sorted(pairs, key=lambda ab_: ab_[0] + ab_[1] * TAU); print('различных Δc: %d (пар слоёв %d)' % (len(DCS), sum(len(v) for v in pairs.values())), flush=True)
Zhat = {kk: {} for kk in KEYS}
for di, dc in enumerate(DCS):
    s2 = interval2(*dc); comp = s2 > 1e-6                                                  # точно: интервал² ∈ Z[τ], нуль — только при (0, 0); светоподобные пары исключены
    Wm = comp.astype(FT) if M == 0 else (comp * j0(M * np.sqrt(np.maximum(s2, 0.0)))).astype(FT)
    ZB = (Wm @ Ball.real) + 1j * (Wm @ Ball.imag)                                          # (Z ∘ w) B — плотно
    for ki, kk in enumerate(KEYS):
        Zhat[kk][dc] = (B[kk].conj().T @ ZB[:, kk_off[ki]:kk_off[ki + 1]]).astype(CT)
    if di % 20 == 0: print('   Ẑ: %d / %d   %.0f с' % (di + 1, len(DCS), time.time() - T0), flush=True)
print('Ẑ посчитаны   %.0f с' % (time.time() - T0), flush=True)
# ---- по секторам: K, iΔ, спектр, W₊ ----
diagW = np.zeros((nt, n)); LAM = {}; VEC = {}; recs = []; npos = 0
orb_id = np.empty(n, int)
for oi, o in enumerate(ORBS): orb_id[o] = oi
nev_o = np.array([pres_orb[:, oi].sum() * len(ORBS[oi]) for oi in range(norb)], float); nev_l = pres.sum(0).astype(float); MB = 64
MID = (C >= T / 4 - 1e-9) & (C <= 3 * T / 4 + 1e-9); EARLY = C < 0.15 * T; LATE = C > 0.85 * T
nev_o_mid = np.array([pres_orb[MID][:, oi].sum() * len(ORBS[oi]) for oi in range(norb)], float); nev_l_mid = pres[MID].sum(0).astype(float)
cls_orb = np.array([CLSN.index(tcls[lab_typ[o[0]]]) for o in ORBS]); Pi = [np.zeros((norb, norb)) for _ in CUTSPEC]; PiM = [np.zeros((norb, norb)) for _ in CUTSPEC]; small = []
EN = np.zeros((6, len(AVALS))); E0 = 0.0; NP = np.zeros(6); MEDS = []
for kk in KEYS:
    Nk = NK[kk]; K = np.zeros((Nk, Nk), np.complex128); ok = off[kk]; ec = evc[kk]
    for dc, pl in pairs.items():
        Zk = Zhat[kk][dc]
        for t0, t1 in pl:
            if len(ec[t0]) == 0 or len(ec[t1]) == 0: continue
            K[ok[t0]:ok[t0 + 1], ok[t1]:ok[t1 + 1]] = Zk[np.ix_(ec[t0], ec[t1])]
    iD = 1j * (K - K.conj().T); lam, V = la.eigh(iD); LAM[kk] = lam; o = np.argsort(-lam); VEC[kk] = V[:, o[:NVEC]].astype(np.complex64); npos += int((lam > 1e-9).sum())
    if PI or PIMID or SMALL or ENERGY:                                                         # отклик моря по орбитам меток, полный спектр сектора
        amax = np.abs(lam).max(); thr = [v * amax if kd == 'rel' else v for kd, v in CUTSPEC]; tmin = min(thr)
        tpos = np.empty(Nk, int); cpos = np.empty(Nk, int)
        for t in range(nt): tpos[ok[t]:ok[t + 1]] = t; cpos[ok[t]:ok[t + 1]] = cls_orb[corb[kk][ec[t]]]
        if SMALL:                                                                              # моды с наименьшими |λ| выше 1e-6·max: где живут по времени и по классам
            cand = np.nonzero(np.abs(lam) > 1e-6 * amax)[0]; cand = cand[np.argsort(np.abs(lam[cand]))[:SMALL]]
            for j in cand:
                p = np.abs(V[:, j]) ** 2; small.append((abs(lam[j]), lam[j], kk, p[EARLY[tpos]].sum(), p[LATE[tpos]].sum(), p[MID[tpos]].sum(), [p[cpos == c_].sum() for c_ in range(5)]))
        if ENERGY:                                                                             # конечная амплитуда: E(a) = −½ Σ|λ(iΔ + a·med·Φ)|, Φ — индикатор класса (5) или постоянная
            nzl = np.abs(lam)[np.abs(lam) > 1e-9 * amax]; med = float(np.median(nzl)); MEDS.append(med); E0 += -0.5 * np.abs(lam).sum()
            for p_ in range(6):
                phi = (cpos == p_).astype(float) if p_ < 5 else np.ones(Nk); NP[p_] += phi.sum()
                for ai, a_ in enumerate(AVALS):
                    e_ = la.eigvalsh(iD + np.diag(a_ * med * phi)); EN[p_, ai] += -0.5 * np.abs(e_).sum()
        neg = pos_ = np.array([], int); Un = None
        if PI or PIMID: big = np.abs(lam) > tmin; neg = np.nonzero((lam < 0) & big)[0]; pos_ = np.nonzero((lam > 0) & big)[0]
        rows_o = collections.defaultdict(list); rows_m = collections.defaultdict(list)
        for t in range(nt):
            for i_, c in enumerate(ec[t]):
                o_ = int(corb[kk][c]); rows_o[o_].append(ok[t] + i_)
                if MID[t]: rows_m[o_].append(ok[t] + i_)
        orbs_k = sorted(rows_o); rows_o = {o_: np.array(r_) for o_, r_ in rows_o.items()}; rows_m = {o_: np.array(r_) for o_, r_ in rows_m.items()}
        Up = V[:, pos_].astype(np.complex64); an = np.abs(lam[neg]); ap = np.abs(lam[pos_])
        for mb in range(0, len(neg), MB):
            mn = neg[mb:mb + MB]; Un = V[:, mn].astype(np.complex64); sW = np.sqrt(2.0 / (an[mb:mb + MB][:, None] + ap[None, :])).astype(np.float32)
            for rows_d, Pis, on in ((rows_o, Pi, PI), (rows_m, PiM, PIMID)):
                if not on: continue
                ol = [o_ for o_ in orbs_k if o_ in rows_d]; Ym0 = np.empty((len(ol), len(mn) * len(pos_)), np.complex64)
                for oi_, o_ in enumerate(ol):
                    r_ = rows_d[o_]; Ym0[oi_] = ((Un[r_].conj().T @ Up[r_]) * sW).ravel()
                for ci, th in enumerate(thr):
                    Ym = Ym0 * ((an[mb:mb + MB][:, None] > th) & (ap[None, :] > th)).ravel()[None, :]
                    Pis[ci][np.ix_(ol, ol)] += np.real(Ym @ Ym.conj().T)
        del Up, Un
    Wp = (V[:, lam > 0] * lam[lam > 0]) @ V[:, lam > 0].conj().T
    for t in range(nt):                                                                       # диагональ W₊ в базисе событий (метки)
        c_ = ec[t]
        if len(c_) == 0: continue
        Bt = B[kk][pres[t]][:, c_]; Wtt = Wp[ok[t]:ok[t + 1], ok[t]:ok[t + 1]]
        diagW[t, pres[t]] += np.real(np.einsum('ia,ia->i', Bt @ Wtt, Bt.conj()))
    for q in o[:3]:                                                                            # дома старших векторов
        v = V[:, q]; prof = np.zeros(n)
        for t in range(nt):
            c_ = ec[t]
            if len(c_): prof[pres[t]] += np.abs(B[kk][pres[t]][:, c_] @ v[ok[t]:ok[t + 1]]) ** 2
        prof /= max(prof.sum(), 1e-30); recs.append((float(lam[q]), kk, [float(prof[m_].sum()) for m_ in CLS.values()]))
    del K, iD, V, Wp
lam_all = np.concatenate([LAM[kk] for kk in KEYS])
print('iΔ: событий %d, положительных собственных значений %d; |λ|: макс %.3f, медиана положительных %.4f, наименьшее положительное %.2e   %.0f с' % (
    N, npos, np.abs(lam_all).max(), np.median(lam_all[lam_all > 1e-9]), lam_all[lam_all > 1e-9].min(), time.time() - T0), flush=True)
print('диагональ W₊ по классам меток (среднее по присутствующим событиям; доля класса в следе W₊):', flush=True)
tr = float((diagW * pres).sum())
for nm, m_ in CLS.items():
    v = diagW[:, m_][pres[:, m_]]; print('   %-14s %.4f  (доля следа %.3f при доле событий %.3f)' % (nm, v.mean(), v.sum() / tr, pres[:, m_].sum() / N), flush=True)
recs.sort(key=lambda r_: -r_[0])
print('старшие собственные значения iΔ (сектор; дома %s):' % '/'.join(CLS.keys()), flush=True)
for lam_, kk, hm in recs[:24]: print('   λ = %.3f  k=%s  дома %s' % (lam_, ''.join(map(str, kk)), '/'.join('%.2f' % x for x in hm)), flush=True)
def pi_modes(Pis, nv_o, nv_l, title, nmodes=4):
    Dh = 1 / np.sqrt(np.maximum(nv_o, 1e-300)); out = []
    for ci, (kd, v) in enumerate(CUTSPEC):
        lamP, Vv = la.eigh(Dh[:, None] * Pis[ci] * Dh[None, :]); oP = np.argsort(-lamP); out.append(lamP)
        print('%s (по %d орбитам меток, полные спектры %d секторов, событий в проекторах %d; обрезка ядра %s): моды — λ; доли Σ_события φ² по классам; старшие типы (n₀, n_τ⁻¹, n₁, n_τ):' % (title, norb, len(KEYS), int(nv_o.sum()), cutname(kd, v)), flush=True)
        for r in range(nmodes):
            f = Dh * Vv[:, oP[r]]; phi = f[orb_id]; w2 = nv_l * phi ** 2; w2 /= max(w2.sum(), 1e-300); sh = collections.OrderedDict((c_, 0.0) for c_ in CLSN); wt = np.zeros(len(types))
            for l_ in range(n): sh[tcls[lab_typ[l_]]] += w2[l_]; wt[lab_typ[l_]] += w2[l_]
            top = np.argsort(-wt)[:4]
            print('   мода %d (λ = %.4f): %s; типы %s; знак + у %.2f меток' % (r + 1, lamP[oP[r]], ', '.join('%s %.2f' % kv for kv in sh.items()), ' '.join('%s:%.2f' % (''.join(str(int(x)) for x in types[t_]), wt[t_]) for t_ in top), (phi > 0).mean()), flush=True)
    return out
if ENERGY:
    print('конечная амплитуда: E(0) = −½ Σ|λ| = %.4f на событие (всего %d); медиана |λ| сектора без ядра: мин %.3f, медиана %.3f, макс %.3f; a — в единицах медианы своего сектора' % (E0 / N, N, min(MEDS), float(np.median(MEDS)), max(MEDS)), flush=True)
    print('ΔE(a) = E(a) − E(0) на событие профиля (индикатор класса — N_p его событий; постоянный — все N); a = %s:' % ' '.join('%g' % a_ for a_ in AVALS), flush=True)
    for p_ in range(6): print('   %-12s N = %6d   %s' % (CLSN[p_] if p_ < 5 else 'постоянный', NP[p_], '  '.join('%+.5f' % ((EN[p_, ai] - E0) / NP[p_]) for ai in range(len(AVALS)))), flush=True)
if PI: LP = pi_modes(Pi, nev_o, nev_l, 'Π, всё окно')
if PIMID: LPM = pi_modes(PiM, nev_o_mid, nev_l_mid, 'Π в объёме: проекторы на события t ∈ [T/4, 3T/4] = [%.2f, %.2f], нормировка на их число' % (T / 4, 3 * T / 4))
if SMALL:
    small.sort(key=lambda r_: r_[0]); print('%d мод iΔ с наименьшими |λ| (выше 1e-6·max сектора): λ | сектор k | доля |ψ|² при t < 0.15T / t > 0.85T / t ∈ [T/4, 3T/4] | классы %s:' % (SMALL, '/'.join(CLSN)), flush=True)
    for a_, l_, kk_, e_, lt_, m_, cl_ in small[:SMALL]: print('   λ = %+.5f  k=%s  %.2f / %.2f / %.2f  %s' % (l_, ''.join(map(str, kk_)), e_, lt_, m_, '/'.join('%.2f' % x for x in cl_)), flush=True)
if PI or PIMID or SMALL or ENERGY:
    np.savez(os.path.join(WORK, 'green16_pi_%s_T%g_m%g.npz' % (FORM, T, M)), Pi_cuts=np.array(Pi), PiM_cuts=np.array(PiM), cutspec=np.array([(kd, v) for kd, v in CUTSPEC], dtype=object), nev_o=nev_o, nev_o_mid=nev_o_mid,
             EN=EN, E0=E0, NP=NP, MEDS=np.array(MEDS), AVALS=np.array(AVALS),
             orb_id=orb_id, types=np.array(types), lab_typ=lab_typ, small=np.array([(l_, ''.join(map(str, kk_)), e_, lt_, m_, *cl_) for a_, l_, kk_, e_, lt_, m_, cl_ in small[:SMALL]], dtype=object))
if os.environ.get('SAVE'):                       # pickle: словарь по секторам (ключ — кортеж характеров k)
    import pickle; os.makedirs(WORK, exist_ok=True)
    out = {'C': C, 'Q': Q, 'Y': Y, 'pres': pres, 'diagW': diagW, 'orbs': ORBS, 'keys': KEYS, 'lam': LAM, 'vec': VEC, 'corb': corb, 'evc': evc,
           'bval': {kk: [B[kk][ORBS[oi], ci] for ci, oi in enumerate(corb[kk])] for kk in KEYS}, 'note': 'iΔ = Σ_k B^ев_k V_k diag(λ_k) V_k† (B^ев_k)†; столбец ci сектора k живёт на орбите corb[k][ci] со значениями bval[k][ci]; события сектора k во время t — столбцы evc[k][t], подряд по t'}
    with open(os.path.join(WORK, 'green16_T%g_m%g.pkl' % (T, M)), 'wb') as f: pickle.dump(out, f, protocol=4)
print('готово   %.0f с' % (time.time() - T0), flush=True)

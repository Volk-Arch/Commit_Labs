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
Запуск из goldlab: PYTHONUTF8=1 python checks/green16_31.py   [T=30; M=0 — масса в J0; NVEC=48; SAVE=1]"""
import os, sys, math, time, collections, numpy as np, scipy.linalg as la
from scipy.special import j0
_S = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'goldlab', 'scripts')); sys.path.insert(0, _S)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')))
from k10_31 import thin_set_r, r_of_rho
T0 = time.time(); TAU = (1 + 5 ** 0.5) / 2; TAU_ = (1 - 5 ** 0.5) / 2
R = r_of_rho(0.24); R2 = R * R; T = float(os.environ.get('T', '30')); M = float(os.environ.get('M', '0')); NVEC = int(os.environ.get('NVEC', '48'))
WORK = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'work')
# ---- порядок 1 + 6: времена, метки, присутствие ----
tv = sorted({(round(a + b * TAU, 9), round(a + b * TAU_, 9)) for a in range(-80, 140) for b in range(0, 60) if -1e-9 <= a + b * TAU <= T + 1e-9 and (a + b * TAU_) ** 2 / TAU < R2 - 1e-12})
C = np.array([t[0] for t in tv]); CP = np.array([t[1] for t in tv]); nt = len(C); WIN = R2 - CP ** 2 / TAU
_, cA, cAp, I0, w0 = thin_set_r(R); Y = cA[I0]; Q = (cAp[I0] ** 2).sum(1); n = len(Y)
pres = Q[None, :] < WIN[:, None] - 1e-12; nloc = pres.sum(1); N = int(nloc.sum())
D2 = ((Y[:, None, :] - Y[None, :, :]) ** 2).sum(2).astype(np.float32)
ab = np.abs(Y); ntau = (np.abs(ab - TAU) < 1e-6).sum(1); n1 = (np.abs(ab - 1) < 1e-6).sum(1); ni = (np.abs(ab - 1 / TAU) < 1e-6).sum(1); pock = (n1 == 0) & (ni == 0)
CLS = collections.OrderedDict([('вершины', ntau == 6), ('рёбра', (ntau == 5) & pock), ('ямки n_τ=3–4', pock & (ntau >= 3) & (ntau <= 4)), ('ямки n_τ≤2', pock & (ntau <= 2)),
                               ('стена', (n1 >= 1) & (ni == 0)), ('обод', ni >= 1)])
print('R = %.4f; меток %d; времён %d на [0, %g]; событий %d; m = %g' % (R, n, nt, T, N, M), flush=True)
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
    lst = cols[kk]; Mx = np.zeros((n, len(lst)), np.complex64)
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
    for t1 in range(t0 + 1, nt): pairs[round(C[t1] - C[t0], 9)].append((t0, t1))
DCS = sorted(pairs); print('различных Δc: %d (пар слоёв %d)' % (len(DCS), sum(len(v) for v in pairs.values())), flush=True)
Zhat = {kk: {} for kk in KEYS}
for di, dc in enumerate(DCS):
    lim = TAU * dc * dc; comp = D2 < lim - 1e-9
    Wm = comp.astype(np.float32) if M == 0 else (comp * j0(M * np.sqrt(np.maximum(lim - D2, 0.0)))).astype(np.float32)
    ZB = (Wm @ Ball.real) + 1j * (Wm @ Ball.imag)                                          # (Z ∘ w) B — плотно, float32
    for ki, kk in enumerate(KEYS):
        Zhat[kk][dc] = (B[kk].conj().T @ ZB[:, kk_off[ki]:kk_off[ki + 1]]).astype(np.complex64)
    if di % 20 == 0: print('   Ẑ: %d / %d   %.0f с' % (di + 1, len(DCS), time.time() - T0), flush=True)
print('Ẑ посчитаны   %.0f с' % (time.time() - T0), flush=True)
# ---- по секторам: K, iΔ, спектр, W₊ ----
diagW = np.zeros((nt, n)); LAM = {}; VEC = {}; recs = []; npos = 0
for kk in KEYS:
    Nk = NK[kk]; K = np.zeros((Nk, Nk), np.complex128); ok = off[kk]; ec = evc[kk]
    for dc, pl in pairs.items():
        Zk = Zhat[kk][dc]
        for t0, t1 in pl:
            if len(ec[t0]) == 0 or len(ec[t1]) == 0: continue
            K[ok[t0]:ok[t0 + 1], ok[t1]:ok[t1 + 1]] = Zk[np.ix_(ec[t0], ec[t1])]
    iD = 1j * (K - K.conj().T); lam, V = la.eigh(iD); LAM[kk] = lam; o = np.argsort(-lam); VEC[kk] = V[:, o[:NVEC]].astype(np.complex64); npos += int((lam > 1e-9).sum())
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
if os.environ.get('SAVE'):                       # pickle: словарь по секторам (ключ — кортеж характеров k)
    import pickle; os.makedirs(WORK, exist_ok=True)
    out = {'C': C, 'Q': Q, 'Y': Y, 'pres': pres, 'diagW': diagW, 'orbs': ORBS, 'keys': KEYS, 'lam': LAM, 'vec': VEC, 'corb': corb, 'evc': evc,
           'bval': {kk: [B[kk][ORBS[oi], ci] for ci, oi in enumerate(corb[kk])] for kk in KEYS}, 'note': 'iΔ = Σ_k B^ев_k V_k diag(λ_k) V_k† (B^ев_k)†; столбец ci сектора k живёт на орбите corb[k][ci] со значениями bval[k][ci]; события сектора k во время t — столбцы evc[k][t], подряд по t'}
    with open(os.path.join(WORK, 'green16_T%g_m%g.pkl' % (T, M)), 'wb') as f: pickle.dump(out, f, protocol=4)
print('готово   %.0f с' % (time.time() - T0), flush=True)

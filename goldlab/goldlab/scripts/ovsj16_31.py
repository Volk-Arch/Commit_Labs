"""Вакуум во времени (журнал `track31-doc` §200; вопрос пользователя «пропагатор даёт вакуум — рябь?»): модель 1 + 6 (время + шесть тонких осей), события — с честным бюджетом тени (окно t′² + |y′|² < R²:
у меток с большой тенью событий мало). «Одно правило» (канон 08): свет — сам счёт, iΔ = i(C − Cᵀ), C — матрица «раньше» (Δt > 0, Δt² > |Δy|²); вакуум — положительная часть iΔ (как SJ в 1+1, §57),
море — знак. Рябь вакуума — отклик на скалярный профиль φ(метка), постоянный во времени: Π_oo′ = Σ_{m<0, n>0} 2/(|λ_m| + |λ_n|) Re⟨m|P_o|n⟩⟨m|P_o′|n⟩* (P_o — события с меткой из орбиты o);
цена Σ_события φ² (каждая метка весит числом своих событий). Счёт — по 64 секторам поворотов плоскостей (время повороты не трогает). Вопрос: остаётся ли главная рябь на ободе (как на срезе, §196)
или уходит туда, где событий много. Оговорка: скалярное поле (знак iΔ одинаков для любой функции □; веса — нет)."""
import os, sys, math, time, numpy as np, scipy.linalg as la, scipy.sparse as sp
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
from k10_31 import thin_set_r, r_of_rho
T0 = time.time(); TAU = (1 + 5 ** 0.5) / 2; TAU_ = (1 - 5 ** 0.5) / 2; R = r_of_rho(0.24); K = int(os.environ.get('K', '6')); TM = float(os.environ.get('TMAX', '4.3'))
times = sorted(set((round(a + b * TAU, 10), round(a + b * TAU_, 10)) for a in range(-12, 14) for b in range(-12, 14) if -1e-9 < a + b * TAU <= TM + 1e-9 and abs(a + b * TAU_) < R))
evT = []; evY = []
for t, tp in times:
    _, c_, cp_, I_, w_ = thin_set_r(math.sqrt(R * R - tp * tp), k=K, rax=R); evT.append(np.full(len(I_), t)); evY.append(c_[I_])
evT = np.concatenate(evT); evY = np.concatenate(evY); N = len(evT)
print('K = %d, времена %s; событий %d   %.0f с' % (K, ' '.join('%.3f' % t for t, _ in times), N, time.time() - T0), flush=True)
C = np.zeros((N, N), np.float32)
for i in range(N):
    dt = evT - evT[i]; d2 = ((evY - evY[i]) ** 2).sum(1); C[i] = ((dt > 1e-9) & (dt * dt - d2 > 1e-9))
print('«раньше»: доля %.3f   %.0f с' % (C.mean(), time.time() - T0), flush=True)
# повороты плоскостей на событиях
key = {(round(t, 9),) + tuple(np.round(y, 9)): i for i, (t, y) in enumerate(zip(evT, evY))}
def rot(j):
    Z = evY.copy(); Z[:, 2*j], Z[:, 2*j+1] = -evY[:, 2*j+1], evY[:, 2*j]
    return np.array([key[(round(t, 9),) + tuple(np.round(y, 9))] for t, y in zip(evT, Z)])
maps = [rot(j) for j in range(K // 2)]
seen = np.zeros(N, bool); cols = {}; orbit_of = np.empty(N, int); orbits = []
for i in range(N):
    if seen[i]: continue
    orb = {i}; fr = [i]
    while fr:
        x = fr.pop()
        for mp in maps:
            y_ = int(mp[x])
            if y_ not in orb: orb.add(y_); fr.append(y_)
    orb = sorted(orb); seen[orb] = True; orbit_of[orb] = len(orbits); orbits.append(orb)
    idx = np.array(orb); Rl = [np.zeros((len(orb), len(orb))) for _ in maps]
    pos = {e: q for q, e in enumerate(orb)}
    for j, mp in enumerate(maps):
        for q, e in enumerate(orb): Rl[j][pos[int(mp[e])], q] = 1
    cf = np.array([0.37 + 0.11j, 0.53 - 0.29j, 0.71 + 0.41j])[:len(maps)]; Am = sum(cf[j] * Rl[j] for j in range(len(maps))); ev_, U_ = la.eig(Am)
    for q in range(U_.shape[1]):
        u = U_[:, q] / np.linalg.norm(U_[:, q]); kk = tuple(int(np.round(np.angle(u.conj() @ Rl[j] @ u) / (np.pi / 2))) % 4 for j in range(len(maps)))
        cols.setdefault(kk, []).append((idx, u))
Bs = {}
for kk, lst in cols.items():
    R_ = np.concatenate([x[0] for x in lst]); C_ = np.concatenate([np.full(len(x[0]), ci) for ci, x in enumerate(lst)]); V_ = np.concatenate([x[1] for x in lst])
    Bs[kk] = sp.csr_matrix((V_, (R_, C_)), shape=(N, len(lst)))
print('орбит событий %d, секторов %d (размеры %d … %d)   %.0f с' % (len(orbits), len(Bs), min(b.shape[1] for b in Bs.values()), max(b.shape[1] for b in Bs.values()), time.time() - T0), flush=True)
# профиль — функция орбиты МЕТКИ (не события): все события с метками одной орбиты меток
lab_key = {tuple(np.round(y, 9)): None for y in evY}; labs = list(lab_key); lab_id = {l: i for i, l in enumerate(labs)}; ev_lab = np.array([lab_id[tuple(np.round(y, 9))] for y in evY])
nl = len(labs); Ylab = np.array(labs)
lmaps = []
for j in range(K // 2):
    Z = Ylab.copy(); Z[:, 2*j], Z[:, 2*j+1] = -Ylab[:, 2*j+1], Ylab[:, 2*j]; lmaps.append(np.array([lab_id[tuple(np.round(z, 9))] for z in Z]))
lorb = -np.ones(nl, int); no = 0
for i in range(nl):
    if lorb[i] >= 0: continue
    orb = {i}; fr = [i]
    while fr:
        x = fr.pop()
        for mp in lmaps:
            y_ = int(mp[x])
            if y_ not in orb: orb.add(y_); fr.append(y_)
    lorb[list(orb)] = no; no += 1
ev_lo = lorb[ev_lab]; nev_o = np.bincount(ev_lo, minlength=no).astype(float)
Pi = np.zeros((no, no)); cut = float(os.environ.get('CUT', '1e-6')); nkeep = 0
for kk, B in Bs.items():
    lst = cols[kk]; M1 = np.stack([(u.conj().astype(np.complex64) @ C[idx]) for idx, u in lst])         # B†C по столбцам-орбитам (без копии C в complex)
    Mk = np.column_stack([M1[:, idx] @ u.astype(np.complex64) for idx, u in lst]).astype(complex); del M1   # B†CB ⇒ B†(C − Cᵀ)B = Mk − Mk†
    H = 1j * (Mk - Mk.conj().T); H = (H + H.conj().T) / 2; e, U = la.eigh(H); Bd = B.toarray()
    V = Bd @ U; big = np.abs(e) > cut * np.abs(e).max(); neg = (e < 0) & big; pos = (e > 0) & big; nkeep += big.sum()
    Wm = 2.0 / (np.abs(e[neg])[:, None] + np.abs(e[pos])[None, :]); sW = np.sqrt(Wm)
    Yr = []
    for o in np.unique(ev_lo[np.abs(Bd).sum(1) > 0]):
        m_ = ev_lo == o; X = V[m_][:, neg].conj().T @ V[m_][:, pos]; Yr.append((o, (sW * X).ravel()))
    os_ = np.array([o for o, _ in Yr]); Ym = np.stack([y for _, y in Yr]); Pi[np.ix_(os_, os_)] += np.real(Ym @ Ym.conj().T)
print('мод iΔ (вне ядра) %d из %d   %.0f с' % (nkeep, N, time.time() - T0), flush=True)
ab = np.abs(Ylab); vert = (np.abs(ab - TAU) < 1e-6).all(1); edge = ((ab < 1e-6).sum(1) == 1) & ((np.abs(ab - TAU) < 1e-6).sum(1) == K - 1)
rim = (np.abs(ab - 1 / TAU) < 1e-6).any(1); wall = ((np.abs(ab - 1) < 1e-6).sum(1) == 1) & ~rim
cls = {'вершины': vert, 'сер.рёбер': edge, 'стена': wall, 'обод': rim}
nev_l = np.bincount(ev_lab, minlength=nl).astype(float)
print('событий на метку: вершины %.2f, сер.рёбер %.2f, стена %.2f, обод %.2f, все %.2f' % tuple([nev_l[v].mean() for v in cls.values()] + [nev_l.mean()]), flush=True)
Dh = 1 / np.sqrt(nev_o); lam, Vv = la.eigh(Dh[:, None] * Pi * Dh[None, :]); o_ = np.argsort(-lam)
for r in range(int(os.environ.get('NMODES', '9'))):
    f = Dh * Vv[:, o_[r]]; phi = f[lorb]; w2 = nev_l * phi ** 2; w2 /= w2.sum()
    print('мода %d (λ = %.4f): доля Σ_события φ² — %s; прочее %.2f; знак + у %.2f меток' % (r + 1, lam[o_[r]], ', '.join('%s %.2f' % (k_, w2[v].sum()) for k_, v in cls.items()), 1 - sum(w2[v].sum() for v in cls.values()), (phi > 0).mean()), flush=True)
np.savez(os.path.join(_D, '..', '..', 'work', 'ovsj16_K%d_T%g.npz' % (K, TM)), Pi=Pi, lorb=lorb, nev_o=nev_o, Ylab=Ylab)
print('вакуум 1 + %d: готово   %.0f с' % (K, time.time() - T0))

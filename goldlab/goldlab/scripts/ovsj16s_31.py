"""Спинорная рябь вакуума во времени (журнал `track31-doc` §201): тот же мир 1 + K, что `ovsj16_31`, но вакуум — дираковский: ядро пары A ≺ B — (γ·Δx)·γ⁰ (дискретный Паули — Йордан Дирака:
S = iγ^μ∂_μΔ, ∂_μΔ ∝ Δx_μ на сравнимых парах — «свет = счёт»), γ⁰ = Γ₅ тонкого спинора, γ^a = iΓ_a (квадрат −1, антикоммутируют с γ⁰). H = i(K − K†) — эрмитов; море — отрицательная часть.
Рябь — отклик на профиль φ(метка) с вставкой 1 (как скаляр) и γ⁰ (дираковская масса ψ̄φψ). Сравнение с бесспинорным счётом (§200) при K = 4 — контроль: меняет ли спинор место ряби."""
import os, sys, math, time, numpy as np, scipy.linalg as la, scipy.sparse as sp
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
from k10_31 import thin_set_r, r_of_rho
from worldgen31 import gammas
T0 = time.time(); TAU = (1 + 5 ** 0.5) / 2; TAU_ = (1 - 5 ** 0.5) / 2; R = r_of_rho(0.24); K = int(os.environ.get('K', '4')); TM = float(os.environ.get('TMAX', '6.9'))
times = sorted(set((round(a + b * TAU, 10), round(a + b * TAU_, 10)) for a in range(-12, 14) for b in range(-12, 14) if -1e-9 < a + b * TAU <= TM + 1e-9 and abs(a + b * TAU_) < R))
evT = []; evY = []
for t, tp in times:
    _, c_, cp_, I_, w_ = thin_set_r(math.sqrt(R * R - tp * tp), k=K, rax=R); evT.append(np.full(len(I_), t)); evY.append(c_[I_])
evT = np.concatenate(evT); evY = np.concatenate(evY); N = len(evT)
Gm, _ = gammas(K); Gm = [np.array(g, complex) for g in Gm]; d = Gm[0].shape[0]
g5 = np.eye(d, dtype=complex)
for g in Gm: g5 = g5 @ g
g5 = g5 / np.sqrt((g5 @ g5)[0, 0]); g5 = (g5 + g5.conj().T) / 2
gam = [g5] + [1j * g for g in Gm]                                                   # γ⁰, γ^a
print('K = %d, событий %d, спинор %d; {γ⁰,γ^a} = %.1e   %.0f с' % (K, N, d, max(np.abs(gam[0] @ x + x @ gam[0]).max() for x in gam[1:]), time.time() - T0), flush=True)
dT = evT[None, :] - evT[:, None]; dY = evY[None, :, :] - evY[:, None, :]; Cm = ((dT > 1e-9) & (dT ** 2 - (dY ** 2).sum(2) > 1e-9)).astype(np.float32)
Kf = np.zeros((N * d, N * d), np.complex64)
comps = [dT] + [-dY[:, :, a] for a in range(K)]                                     # γ·Δx = γ⁰Δt − γ^aΔy_a
for mu in range(K + 1):
    Kf += np.kron((Cm * comps[mu]).astype(np.float32), (gam[mu] @ g5).astype(np.complex64))
del dT, dY
Kf -= Kf.conj().T.copy(); Kf *= np.complex64(1j); H = Kf; del Kf
print('ядро собрано; эрмитовость %.1e   %.0f с' % (np.abs(H - H.conj().T).max(), time.time() - T0), flush=True)
key = {(round(t, 9),) + tuple(np.round(y, 9)): i for i, (t, y) in enumerate(zip(evT, evY))}
def rot(j):
    Z = evY.copy(); Z[:, 2*j], Z[:, 2*j+1] = -evY[:, 2*j+1], evY[:, 2*j]
    return np.array([key[(round(t, 9),) + tuple(np.round(y, 9))] for t, y in zip(evT, Z)])
maps = [rot(j) for j in range(K // 2)]; Rs = []
for j, mp in enumerate(maps):
    a, b = 2*j, 2*j+1; best = None
    for sg in (1, -1):
        S = (np.eye(d) + sg * Gm[a] @ Gm[b]) / np.sqrt(2); P = sp.csr_matrix((np.ones(N), (mp, np.arange(N))), shape=(N, N)); Rm = sp.kron(P, sp.csr_matrix(S)).tocsr()
        x = np.random.default_rng(1).normal(size=N * d).astype(complex); cm = np.linalg.norm(Rm @ (H @ x) - H @ (Rm @ x)) / np.linalg.norm(H @ x)
        if best is None or cm < best[0]: best = (cm, Rm)
    Rs.append(best[1]); print('поворот %d коммутирует до %.1e' % (j, best[0]), flush=True)
seen = np.zeros(N, bool); cols = {}; cf = np.array([0.37 + 0.11j, 0.53 - 0.29j, 0.71 + 0.41j])
for i in range(N):
    if seen[i]: continue
    orb = {i}; fr = [i]
    while fr:
        x_ = fr.pop()
        for mp in maps:
            y_ = int(mp[x_])
            if y_ not in orb: orb.add(y_); fr.append(y_)
    orb = sorted(orb); seen[orb] = True; idx = np.array([[s_ * d + q for q in range(d)] for s_ in orb]).ravel()
    Rl = [Rm[idx][:, idx].toarray() for Rm in Rs]; Am = sum(cf[j] * Rl[j] for j in range(len(Rl))); ev_, U_ = la.eig(Am); grp = {}
    for q in range(U_.shape[1]):
        u = U_[:, q] / np.linalg.norm(U_[:, q]); kk = tuple(int(np.round(np.angle(u.conj() @ Rl[j] @ u) / (np.pi / 4))) % 8 for j in range(len(Rl))); grp.setdefault(kk, []).append(u)
    for kk, us in grp.items():
        Qo, Ro = np.linalg.qr(np.array(us).T); rk = int((np.abs(np.diag(Ro)) > 1e-9).sum())
        for q in range(rk): cols.setdefault(kk, []).append((idx, Qo[:, q]))
lab_id = {}; ev_lab = np.array([lab_id.setdefault(tuple(np.round(y, 9)), len(lab_id)) for y in evY]); nl = len(lab_id); Ylab = np.array(list(lab_id.keys()))
lmaps = []
for j in range(K // 2):
    Z = Ylab.copy(); Z[:, 2*j], Z[:, 2*j+1] = -Ylab[:, 2*j+1], Ylab[:, 2*j]; lmaps.append(np.array([lab_id[tuple(np.round(z, 9))] for z in Z]))
lorb = -np.ones(nl, int); no = 0
for i in range(nl):
    if lorb[i] >= 0: continue
    orb = {i}; fr = [i]
    while fr:
        x_ = fr.pop()
        for mp in lmaps:
            y_ = int(mp[x_])
            if y_ not in orb: orb.add(y_); fr.append(y_)
    lorb[list(orb)] = no; no += 1
ev_lo = lorb[ev_lab]; nev_o = np.bincount(ev_lo, minlength=no).astype(float)
row_lo = np.repeat(ev_lo, d)
ins = {'1': np.eye(d), 'γ⁰': g5}
Pis = {k_: np.zeros((no, no)) for k_ in ins}
for kk, lst in cols.items():
    R_ = np.concatenate([x[0] for x in lst]); C_ = np.concatenate([np.full(len(x[0]), ci) for ci, x in enumerate(lst)]); V_ = np.concatenate([x[1] for x in lst])
    B = sp.csr_matrix((V_, (R_, C_)), shape=(N * d, len(lst))); Bd = B.toarray()
    h = Bd.conj().T @ (H @ Bd); h = (h + h.conj().T) / 2; e, U = la.eigh(h); V = Bd @ U
    big = np.abs(e) > 1e-6 * np.abs(e).max(); neg = (e < 0) & big; pos = (e > 0) & big; sW = np.sqrt(2.0 / (np.abs(e[neg])[:, None] + np.abs(e[pos])[None, :]))
    for nm, M in ins.items():
        MV = (V.reshape(N, d, -1).transpose(0, 2, 1) @ M.T).transpose(0, 2, 1).reshape(N * d, -1)       # (1 ⊗ M) V
        Yr = []; os_ = np.unique(row_lo[np.abs(Bd).sum(1) > 0])
        for o in os_:
            m_ = row_lo == o; X = V[m_][:, neg].conj().T @ MV[m_][:, pos]; Yr.append((sW * X).ravel())
        Ym = np.stack(Yr); Pis[nm][np.ix_(os_, os_)] += np.real(Ym @ Ym.conj().T)
print('секторов %d   %.0f с' % (len(cols), time.time() - T0), flush=True)
ab = np.abs(Ylab); vert = (np.abs(ab - TAU) < 1e-6).all(1); edge = ((ab < 1e-6).sum(1) == 1) & ((np.abs(ab - TAU) < 1e-6).sum(1) == K - 1)
rim = (np.abs(ab - 1 / TAU) < 1e-6).any(1); wall = ((np.abs(ab - 1) < 1e-6).sum(1) == 1) & ~rim
cls = {'вершины': vert, 'сер.рёбер': edge, 'стена': wall, 'обод': rim}; nev_l = np.bincount(ev_lab, minlength=nl).astype(float)
for nm, Pi in Pis.items():
    Dh = 1 / np.sqrt(nev_o); lam, Vv = la.eigh(Dh[:, None] * Pi * Dh[None, :]); o_ = np.argsort(-lam)
    for r in range(4):
        f = Dh * Vv[:, o_[r]]; phi = f[lorb]; w2 = nev_l * phi ** 2; w2 /= w2.sum()
        print('[вставка %s] мода %d (λ = %.4f): %s; прочее %.2f; знак + у %.2f меток' % (nm, r + 1, lam[o_[r]], ', '.join('%s %.2f' % (k_, w2[v].sum()) for k_, v in cls.items()), 1 - sum(w2[v].sum() for v in cls.values()), (phi > 0).mean()), flush=True)
np.savez(os.path.join(_D, '..', '..', 'work', 'ovsj16s_K%d_T%g.npz' % (K, TM)), Pi1=Pis['1'], Pig=Pis['γ⁰'], lorb=lorb, nev_o=nev_o, Ylab=Ylab)
print('спинорная рябь: готово   %.0f с' % (time.time() - T0))

"""Спинорная рябь вакуума во времени на шести осях (журнал `track31-doc` §203): то же, что `ovsj16s_31` (ядро (γ·Δx)γ⁰ на сравнимых парах, H = i(K − K†), море — отрицательная часть),
но без полной матрицы: блоки секторов поворотов собираются по орбитам событий, пачками секторов; отклик Π — в пространстве **типов меток** (19 типов (n₀, n_{τ⁻¹}, n₁, n_τ), §159) с вставками 1 и γ⁰.
Печать: главные моды Π (доли вершины / середины рёбер / стена / обод / прочее) и юкава семейства оператора §192 (канал C) от них."""
import os, sys, math, time, numpy as np, scipy.linalg as la, scipy.sparse as sp
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
from k10_31 import thin_set_r, r_of_rho
from worldgen31 import gammas
T0 = time.time(); TAU = (1 + 5 ** 0.5) / 2; TAU_ = (1 - 5 ** 0.5) / 2; R = r_of_rho(0.24); K = int(os.environ.get('K', '6')); TM = float(os.environ.get('TMAX', '3.0'))
BATCH = int(os.environ.get('BATCH', '8'))
times = sorted(set((round(a + b * TAU, 10), round(a + b * TAU_, 10)) for a in range(-12, 14) for b in range(-12, 14) if -1e-9 < a + b * TAU <= TM + 1e-9 and abs(a + b * TAU_) < R))
evT = []; evY = []
for t, tp in times:
    _, c_, cp_, I_, w_ = thin_set_r(math.sqrt(R * R - tp * tp), k=K, rax=R); evT.append(np.full(len(I_), t)); evY.append(c_[I_])
evT = np.concatenate(evT); evY = np.concatenate(evY); N = len(evT)
Gm, _ = gammas(K); Gm = [np.array(g, complex) for g in Gm]; d = Gm[0].shape[0]
g5 = np.eye(d, dtype=complex)
for g in Gm: g5 = g5 @ g
g5 = g5 / np.sqrt((g5 @ g5)[0, 0]); g5 = (g5 + g5.conj().T) / 2
gam = [g5] + [1j * g for g in Gm]; Mmu = [g @ g5 for g in gam]; MmuH = [m.conj().T for m in Mmu]
print('K = %d, событий %d × спинор %d = %d   %.0f с' % (K, N, d, N * d, time.time() - T0), flush=True)
# повороты на событиях и спинорный множитель — знак выбираем по ядру пары: S M(e,f) S† = M(Re, Rf)
key = {(round(t, 9),) + tuple(np.round(y, 9)): i for i, (t, y) in enumerate(zip(evT, evY))}
def rot(j):
    Z = evY.copy(); Z[:, 2*j], Z[:, 2*j+1] = -evY[:, 2*j+1], evY[:, 2*j]
    return np.array([key[(round(t, 9),) + tuple(np.round(y, 9))] for t, y in zip(evT, Z)])
maps = [rot(j) for j in range(K // 2)]
def pairM(e, f): return sum(c_ * M for c_, M in zip([evT[f] - evT[e]] + list(-(evY[f] - evY[e])), Mmu))
Ss = []; rng = np.random.default_rng(5)
for j, mp in enumerate(maps):
    a, b = 2*j, 2*j+1; best = None
    for sg in (1, -1):
        S = (np.eye(d) + sg * Gm[a] @ Gm[b]) / np.sqrt(2); err = 0
        for _ in range(20):
            e, f = rng.integers(N, size=2); err += np.abs(S @ pairM(e, f) @ S.conj().T - pairM(mp[e], mp[f])).max()
        if best is None or err < best[0]: best = (err, S)
    Ss.append(best[1]); print('поворот %d: ошибка ковариантности ядра %.1e' % (j, best[0]), flush=True)
# орбиты событий и базисы секторов внутри орбит
seen = np.zeros(N, bool); orbs = []; cf = np.array([0.37 + 0.11j, 0.53 - 0.29j, 0.71 + 0.41j])
for i in range(N):
    if seen[i]: continue
    orb = {i}; fr = [i]
    while fr:
        x_ = fr.pop()
        for mp in maps:
            y_ = int(mp[x_])
            if y_ not in orb: orb.add(y_); fr.append(y_)
    orb = sorted(orb); seen[orb] = True; s = len(orb); pos = {e: q for q, e in enumerate(orb)}
    Rl = []
    for j, mp in enumerate(maps):
        P = np.zeros((s, s))
        for q, e in enumerate(orb): P[pos[int(mp[e])], q] = 1
        Rl.append(np.kron(P, Ss[j]))
    Am = sum(cf[j] * Rl[j] for j in range(len(Rl))); ev_, U_ = la.eig(Am); grp = {}
    for q in range(U_.shape[1]):
        u = U_[:, q] / np.linalg.norm(U_[:, q]); kk = tuple(int(np.round(np.angle(u.conj() @ Rl[j] @ u) / (np.pi / 4))) % 8 for j in range(len(Rl))); grp.setdefault(kk, []).append(u)
    sec = {}
    for kk, us in grp.items():
        Qo, Ro = np.linalg.qr(np.array(us).T); rk = int((np.abs(np.diag(Ro)) > 1e-9).sum()); sec[kk] = Qo[:, :rk]
    orbs.append((np.array(orb), sec))
sectors = sorted({kk for _, sec in orbs for kk in sec}); col0 = {}
for kk in sectors:
    off = 0; col0[kk] = {}
    for oi, (orb, sec) in enumerate(orbs):
        if kk in sec: col0[kk][oi] = off; off += sec[kk].shape[1]
nk = {kk: sum(sec[kk].shape[1] for _, sec in orbs if kk in sec) for kk in sectors}
print('орбит событий %d, секторов %d, размеры %d … %d   %.0f с' % (len(orbs), len(sectors), min(nk.values()), max(nk.values()), time.time() - T0), flush=True)
def Bk(kk):
    R_, C_, V_ = [], [], []
    for oi, (orb, sec) in enumerate(orbs):
        if kk not in sec: continue
        U = sec[kk]; rows = (orb[:, None] * d + np.arange(d)[None, :]).ravel()
        for q in range(U.shape[1]): R_.append(rows); C_.append(np.full(len(rows), col0[kk][oi] + q)); V_.append(U[:, q])
    return sp.csr_matrix((np.concatenate(V_), (np.concatenate(R_), np.concatenate(C_))), shape=(N * d, nk[kk]))
# типы меток (19 типов §159) и метки событий
ab = np.abs(evY)
def typ(row): return (int((row < 1e-6).sum()), int((np.abs(row - 1 / TAU) < 1e-6).sum()), int((np.abs(row - 1) < 1e-6).sum()), int((np.abs(row - TAU) < 1e-6).sum()))
ev_typ_t = [typ(r_) for r_ in ab]; types = sorted(set(ev_typ_t)); tid = {t_: i for i, t_ in enumerate(types)}; ev_typ = np.array([tid[t_] for t_ in ev_typ_t]); nt = len(types)
nev_t = np.bincount(ev_typ, minlength=nt).astype(float)
print('типов меток %d' % nt, flush=True)
ins = {'1': np.eye(d), 'γ⁰': g5}
Pis = {k_: np.zeros((nt, nt)) for k_ in ins}
Ptyp = {nm: [sp.kron(sp.diags((ev_typ == a).astype(float)), sp.csr_matrix(M)).tocsr() for a in range(nt)] for nm, M in ins.items()}
# пачки секторов; накопленный Π сохраняется после каждой пачки (продолжение с места падения: RESUME=1)
bstarts = list(range(0, len(sectors), BATCH)); bsel = bstarts[int(os.environ.get('B_START', '0')):int(os.environ.get('B_END', str(len(bstarts))))]
ckpt = os.path.join(_D, '..', '..', 'work', 'ovsj16s6_K%d_T%g_ckpt.npz' % (K, TM)); done = set()
if os.environ.get('RESUME') and os.path.exists(ckpt):
    z_ = np.load(ckpt); Pis = {'1': z_['Pi1'], 'γ⁰': z_['Pig']}; done = set(int(x) for x in z_['done']); print('продолжаю: готово пачек %d' % len(done), flush=True)
Mc = [m.astype(np.complex64) for m in Mmu]; McH = [m.astype(np.complex64) for m in MmuH]
for b0 in bsel:
    if b0 in done: continue
    batch = sectors[b0:b0 + BATCH]; hs = {kk: np.zeros((nk[kk], nk[kk]), np.complex64) for kk in batch}; Bb = {kk: Bk(kk) for kk in batch}
    for oi, (orb, sec) in enumerate(orbs):
        ks = [kk for kk in batch if kk in sec]
        if not ks: continue
        s = len(orb); dT = evT[None, :] - evT[orb][:, None]; dY = evY[None, :, :] - evY[orb][:, None, :]; tl = dT ** 2 - (dY ** 2).sum(2)
        Cf = ((dT > 1e-9) & (tl > 1e-9)).astype(np.float32); Cb = ((dT < -1e-9) & (tl > 1e-9)).astype(np.float32)
        comps = [dT] + [-dY[:, :, a] for a in range(K)]
        Acat = np.concatenate([(Cf * c_).astype(np.float32) for c_ in comps] + [(Cb * c_).astype(np.float32) for c_ in comps], 0)   # (2(K+1)s × N)
        for kk in ks:
            U = sec[kk].astype(np.complex64); m = U.shape[1]; Uc = U.conj().reshape(s, d, m)
            # строки H по событиям орбиты, свёрнутые с базисом сектора без сборки полной строки: T = U† H_орбиты
            Vcat = np.concatenate([np.einsum('eim,ij->emj', Uc, M).reshape(s, m * d) for M in Mc] + [np.einsum('eim,ij->emj', Uc, M).reshape(s, m * d) for M in McH], 0)
            T = (1j * (Acat.T @ Vcat)).reshape(N, m, d).transpose(1, 0, 2).reshape(m, N * d)
            blk = np.asarray((Bb[kk].T @ T.T).T)
            c0 = col0[kk][oi]; hs[kk][c0:c0 + m, :] = blk
    for kk in batch:
        h = hs[kk].astype(complex); h = (h + h.conj().T) / 2; e, U = la.eigh(h); del hs[kk], h
        big = np.abs(e) > 1e-6 * np.abs(e).max(); neg = (e < 0) & big; posm = (e > 0) & big; W = 2.0 / (np.abs(e[neg])[:, None] + np.abs(e[posm])[None, :])
        Un = U[:, neg]; Up = U[:, posm]; B = Bb[kk]; del U
        for nm in ins:
            Xs = []
            for a in range(nt):
                A = (B.conj().T @ (Ptyp[nm][a] @ B)).toarray(); Xs.append((Un.conj().T @ A @ Up).astype(np.complex64)); del A
            for a in range(nt):
                for b_ in range(a, nt):
                    v = float(np.real((W * Xs[a] * Xs[b_].conj()).sum())); Pis[nm][a, b_] += v
                    if b_ != a: Pis[nm][b_, a] += v
            del Xs
    done.add(b0); np.savez(ckpt, Pi1=Pis['1'], Pig=Pis['γ⁰'], done=np.array(sorted(done)))
    print('  секторы %d–%d готовы (пачек %d из %d)   %.0f с' % (b0, b0 + len(batch) - 1, len(done), len(bstarts), time.time() - T0), flush=True)
tag = '_b%s-%s' % (os.environ.get('B_START', '0'), os.environ.get('B_END', 'all')) if (os.environ.get('B_START') or os.environ.get('B_END')) else ''
np.savez(os.path.join(_D, '..', '..', 'work', 'ovsj16s6_K%d_T%g%s.npz' % (K, TM, tag)), Pi1=Pis['1'], Pig=Pis['γ⁰'], types=np.array(types), nev_t=nev_t)
if tag:
    import glob
    parts = sorted(glob.glob(os.path.join(_D, '..', '..', 'work', 'ovsj16s6_K%d_T%g_b*.npz' % (K, TM))))
    print('частей сохранено: %d (%s)' % (len(parts), ', '.join(os.path.basename(p_) for p_ in parts)), flush=True)
    if os.environ.get('COMBINE'):
        Pis = {'1': sum(np.load(p_)['Pi1'] for p_ in parts), 'γ⁰': sum(np.load(p_)['Pig'] for p_ in parts)}
    else:
        sys.exit(0)
def cls_of(t_):
    n0, ni, n1, nt_ = t_
    if nt_ == K: return 'вершины'
    if n0 == 1 and nt_ == K - 1: return 'сер.рёбер'
    if ni > 0: return 'обод'
    if n1 == 1: return 'стена'
    return 'прочее'
tcls = [cls_of(t_) for t_ in types]
for nm, Pi in Pis.items():
    Dh = 1 / np.sqrt(nev_t); lam, Vv = la.eigh(Dh[:, None] * Pi * Dh[None, :]); o_ = np.argsort(-lam)
    for r in range(4):
        f = Dh * Vv[:, o_[r]]; w2 = nev_t * f ** 2; w2 /= w2.sum(); sh = {}
        for c_, x in zip(tcls, w2): sh[c_] = sh.get(c_, 0) + x
        print('[вставка %s] мода %d (λ = %.4f): %s' % (nm, r + 1, lam[o_[r]], ', '.join('%s %.2f' % kv for kv in sorted(sh.items(), key=lambda z: -z[1]))), flush=True)
print('спинорная рябь, шесть осей: готово   %.0f с' % (time.time() - T0))

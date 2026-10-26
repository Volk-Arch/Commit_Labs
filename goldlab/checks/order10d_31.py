"""Пилот §35 в 10D (разбор 26 окт., §4.2): оператор первого порядка ИЗ ПОРЯДКА на срезе 10D-кристалла (время + 3 толстых + 6 тонких), ящик |x_i| ≤ L/2 по толстым осям.
Соглашения ядра (core.py): мир t = c·√τ, тень времени c′/√τ, форма τc² − |Δx⃗|² − |Δy|²; окно (c′)²/τ + |x⃗′|² + |y′|² < R², R = r_of_rho(0.24); тонкие метки — самодуальный куб.
Срез c = 0: события (x⃗, ℓ); слои c = τ⁻¹ (c′ = −τ) и c = 1 (c′ = 1) — «ближайший слой»; F — все отношения срез → слой (§35).
G = Σ_{A=1}^{9} Γ_A ⊗ (Δ_A ∘ F): Γ — Cl(9) в 16 измерениях (Γ₁₋₃ — толстые оси, Γ₄₋₉ — тонкие); двудольный D = [[0, G], [G†, 0]] — 32 компоненты (спинор тени R¹⁰).
Чтение по 64 секторам поворотов на 90° в тонких плоскостях (события: метка поворачивается, x⃗ на месте): спектр GG† (ненулевые сингулярные числа G), тонкая киральность Γ₇
правых векторов, дома по типу метки (вершины / рёбра / прочие ямки / стена / обод) и по глубине толстой тени |x⃗′|².
Запуск из goldlab: PYTHONIOENCODING=utf-8 python checks/order10d_31.py   [L=2 — ящик; NLOW=48 — сколько низших печатать]"""
import os, sys, math, time, itertools, numpy as np, scipy.linalg as la, scipy.sparse as sp
_S = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'goldlab', 'scripts')); sys.path.insert(0, _S)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')))
from worldgen31 import gammas
from k10_31 import thin_set_r, r_of_rho
from goldlab.core import numbers
T0 = time.time(); TAU = (1 + 5 ** 0.5) / 2; TAU_ = (1 - 5 ** 0.5) / 2
R = r_of_rho(0.24); R2 = R * R; L = float(os.environ.get('L', '2')); NLOW = int(os.environ.get('NLOW', '48'))
_, cA, cAp, I0, w0 = thin_set_r(R); Y = cA[I0]; Q = (cAp[I0] ** 2).sum(1); nlab = len(Y)
xv, xvp = numbers(-L / 2, L / 2, -R, R); o = np.argsort(xv); xv, xvp = xv[o], xvp[o]
P = np.array(list(itertools.product(range(len(xv)), repeat=3))); X = xv[P]; XP2 = (xvp[P] ** 2).sum(1); npt = len(P)
print('R = %.4f; меток %d; толстые значения %s; толстых точек %d; |x′|² ∈ %s' % (R, nlab, ' '.join('%+.3f' % v for v in xv), npt, ' '.join('%.3f' % v for v in sorted(set(np.round(XP2, 3))))), flush=True)
def events(budget):
    ep, el = [], []
    for p in range(npt):
        b = budget - XP2[p]
        if b <= 0: continue
        ls = np.nonzero(Q < b - 1e-12)[0]; ep.append(np.full(len(ls), p)); el.append(ls)
    return np.concatenate(ep), np.concatenate(el)
ep0, el0 = events(R2); n0 = len(ep0)
layers = [(1 / TAU, -TAU), (1.0, 1.0)]
ep1, el1, ec1 = [], [], []
for cv, cpv in layers:
    a_, b_ = events(R2 - cpv ** 2 / TAU); ep1.append(a_); el1.append(b_); ec1.append(np.full(len(a_), cv))
    print('слой c = %.3f (c′ = %+.3f): событий %d' % (cv, cpv, len(a_)), flush=True)
ep1 = np.concatenate(ep1); el1 = np.concatenate(el1); ec1 = np.concatenate(ec1); n1 = len(ep1)
print('срез: событий %d (из них при x⃗ = 0: %d); слои: %d   %.0f с' % (n0, int((XP2[ep0] < 1e-9).sum()), n1, time.time() - T0), flush=True)
# отношения: τc² > |Δx|² + |Δy|²
rows, cols, dX, dY = [], [], [], []
idx0 = {p: np.nonzero(ep0 == p)[0] for p in range(npt)}
for cv, cpv in layers:
    lim = TAU * cv * cv; sel1 = np.nonzero(ec1 == cv)[0]; idx1 = {q: sel1[np.nonzero(ep1[sel1] == q)[0]] for q in range(npt)}
    for p in range(npt):
        ii = idx0[p]
        if len(ii) == 0: continue
        for q in range(npt):
            dx2 = ((X[q] - X[p]) ** 2).sum()
            if dx2 >= lim: continue
            jj = idx1.get(q)
            if jj is None or len(jj) == 0: continue
            D2 = ((Y[el0[ii]][:, None, :] - Y[el1[jj]][None, :, :]) ** 2).sum(2); a_, b_ = np.nonzero(D2 < lim - dx2 - 1e-9)
            if len(a_) == 0: continue
            rows.append(jj[b_]); cols.append(ii[a_]); dX.append(np.repeat((X[q] - X[p])[None, :], len(a_), 0)); dY.append(Y[el1[jj[b_]]] - Y[el0[ii[a_]]])
rows = np.concatenate(rows); cols = np.concatenate(cols); dX = np.concatenate(dX); dY = np.concatenate(dY)
if os.environ.get('CENTER'):                      # §35: место события слоя = среднее связанных с ним событий среза (толстые и тонкие координаты)
    deg1 = np.bincount(rows, minlength=n1).astype(float); Xc = np.zeros((n1, 3)); Yc = np.zeros((n1, 6))
    np.add.at(Xc, rows, X[ep0[cols]]); np.add.at(Yc, rows, Y[el0[cols]]); Xc /= np.maximum(deg1, 1)[:, None]; Yc /= np.maximum(deg1, 1)[:, None]
    dX = Xc[rows] - X[ep0[cols]]; dY = Yc[rows] - Y[el0[cols]]; print('CENTER: места событий слоя — средние их событий среза', flush=True)
W = np.c_[dX, dY]
nrel = len(rows); nzA = (np.abs(W) > 1e-9).sum(1); deg0 = np.bincount(cols, minlength=n0)
print('отношений %d (на событие среза %.1f, мин %d, макс %d); Δ = 0 (та же точка и метка): %d; меняют толстую координату: %d, тонкую: %d, обе: %d   %.0f с' % (
    nrel, nrel / n0, deg0.min(), deg0.max(), int((nzA == 0).sum()), int((np.abs(dX) > 1e-9).any(1).sum()), int((np.abs(dY) > 1e-9).any(1).sum()), int(((np.abs(dX) > 1e-9).any(1) & (np.abs(dY) > 1e-9).any(1)).sum()), time.time() - T0), flush=True)
# Клиффорд Cl(9) в 16 измерениях: 8 гамм Жордана — Вигнера + их произведение
G8, _ = gammas(8); G8 = [np.array(g, complex) for g in G8]; d = 16
G9 = G8[0].copy()
for g in G8[1:]: G9 = G9 @ g
assert np.allclose(G9 @ G9, np.eye(d)) and np.allclose(G9, G9.conj().T) and all(np.allclose(G9 @ g + g @ G9, 0) for g in G8)
Gam = G8[:3] + G8[3:8] + [G9]                                    # Γ₁₋₃ толстые, Γ₄₋₉ тонкие
for a in range(9):
    for b in range(9):
        assert np.allclose(Gam[a] @ Gam[b] + Gam[b] @ Gam[a], 2 * (a == b) * np.eye(d))
P7 = np.eye(d, dtype=complex)
for g in Gam[3:]: P7 = P7 @ g
G7 = 1j * P7; assert np.allclose(G7 @ G7, np.eye(d)) and np.allclose(G7, G7.conj().T)
F_A = [sp.csr_matrix((W[:, A], (rows, cols)), shape=(n1, n0)) for A in range(9)]
# повороты на 90° в тонких плоскостях (метка поворачивается, точка на месте), спинор (1 ± Γ_aΓ_b)/√2
def rotY(Yv, j): Z = Yv.copy(); Z[:, 2*j], Z[:, 2*j+1] = -Yv[:, 2*j+1], Yv[:, 2*j]; return Z
keyl = {tuple(np.round(v, 9)): i for i, v in enumerate(Y)}; rl = [np.array([keyl[tuple(np.round(v, 9))] for v in rotY(Y, j)]) for j in range(3)]
key0 = {(int(p), int(l)): i for i, (p, l) in enumerate(zip(ep0, el0))}; key1 = {(int(p), int(l), round(float(c), 6)): i for i, (p, l, c) in enumerate(zip(ep1, el1, ec1))}
p0 = [np.array([key0[(int(p), int(rl[j][l]))] for p, l in zip(ep0, el0)]) for j in range(3)]
p1 = [np.array([key1[(int(p), int(rl[j][l]), round(float(c), 6))] for p, l, c in zip(ep1, el1, ec1)]) for j in range(3)]
def Gapply(Xm):                                                   # G @ X для плотной матрицы X (n0*d × k)
    k = Xm.shape[1]; out = np.zeros((n1 * d, k), complex); Xr = Xm.reshape(n0, d, k)
    for A in range(9):
        YA = np.einsum('st,nsk->ntk', Gam[A], Xr).reshape(n0, d * k)       # (I ⊗ Γ_A) X
        out += (F_A[A] @ YA).reshape(n1 * d, k)
    return out
RS = []; RL = []; SS = []
rng = np.random.default_rng(3); xt = rng.normal(size=(n0 * d, 1)) + 1j * rng.normal(size=(n0 * d, 1)); Gx = Gapply(xt)
for j in range(3):
    a, b = 3 + 2 * j, 4 + 2 * j; best = None
    for sg in (1, -1):
        S = (np.eye(d) + sg * Gam[a] @ Gam[b]) / np.sqrt(2)
        P0 = sp.csr_matrix((np.ones(n0), (p0[j], np.arange(n0))), shape=(n0, n0)); P1 = sp.csr_matrix((np.ones(n1), (p1[j], np.arange(n1))), shape=(n1, n1))
        R0 = sp.kron(P0, sp.csr_matrix(S)).tocsr(); R1 = sp.kron(P1, sp.csr_matrix(S)).tocsr()
        cm = np.linalg.norm(R1 @ Gx - Gapply(R0 @ xt)) / np.linalg.norm(Gx)
        if best is None or cm < best[0]: best = (cm, R0, R1, S)
    RS.append(best[1]); RL.append(best[2]); SS.append(best[3]); print('поворот %d: G коммутирует до %.1e' % (j, best[0]), flush=True)
# базис секторов: орбиты поворотов — по МЕТКАМ (одни и те же у всех толстых точек и слоёв: окно зависит только от Q, а Q на орбите постоянна),
# поэтому блоки считаются один раз на орбиту меток и переиспользуются; память — complex64/int32
def label_orbits():
    seen = np.zeros(nlab, bool); orbs = []
    for i in range(nlab):
        if seen[i]: continue
        orb = {i}; fr = [i]
        while fr:
            x = fr.pop()
            for j in range(3):
                y_ = int(rl[j][x])
                if y_ not in orb: orb.add(y_); fr.append(y_)
        orb = sorted(orb); seen[orb] = True; orbs.append(orb)
    return orbs
ORBS = label_orbits(); rg = np.random.default_rng(11); cf = rg.normal(size=3) + 1j * rg.normal(size=3); OBLK = []
for orb in ORBS:
    pos = {e: q for q, e in enumerate(orb)}; Rloc = []
    for j in range(3):
        Pm = np.zeros((len(orb), len(orb))); Pm[[pos[int(rl[j][e])] for e in orb], range(len(orb))] = 1.0; Rloc.append(np.kron(Pm, SS[j]))
    A_ = sum(cf[j] * Rloc[j] for j in range(3)); ev, U = la.eig(A_); grp = {}
    for q in range(U.shape[1]):
        u = U[:, q]; kk = tuple(int(np.round(np.angle(u.conj() @ Rloc[j] @ u / (u.conj() @ u)) / (np.pi / 4))) % 8 for j in range(3)); grp.setdefault(kk, []).append(u)
    blk = {}
    for kk, us in grp.items():
        Qo, Ro = np.linalg.qr(np.array(us).T); rk = int((np.abs(np.diag(Ro)) > 1e-9).sum()); blk[kk] = Qo[:, :rk].astype(np.complex64)
    OBLK.append(blk)
print('орбит меток %d (размеры %s); блоки посчитаны   %.0f с' % (len(ORBS), sorted(set(len(o) for o in ORBS)), time.time() - T0), flush=True)
def sector_basis_from_orbits(nev, ev_pt, ev_lab, ev_key):
    """ev_key(p, l) -> индекс события или None; базис = ⊕ по (точка, орбита) одинаковых блоков."""
    acc = {}; pts = np.unique(ev_pt)
    for pnt in pts:
        present = set(ev_lab[ev_pt == pnt].tolist())
        for oi, orb in enumerate(ORBS):
            if orb[0] not in present: continue
            rows_ev_ = np.array([ev_key(int(pnt), l) for l in orb]); idx = (rows_ev_[:, None] * d + np.arange(d)[None, :]).ravel().astype(np.int32)
            for kk, Qo in OBLK[oi].items():
                a = acc.setdefault(kk, [[], [], [], 0]); nz = np.nonzero(np.abs(Qo) > 1e-12)
                a[0].append(idx[nz[0]]); a[1].append((nz[1] + a[3]).astype(np.int32)); a[2].append(Qo[nz]); a[3] += Qo.shape[1]
    B = {}
    for kk, (r_, c_, v_, nc) in acc.items():
        B[kk] = sp.csr_matrix((np.concatenate(v_), (np.concatenate(r_), np.concatenate(c_))), shape=(nev * d, nc), dtype=np.complex64)
    return B
B0 = sector_basis_from_orbits(n0, ep0, el0, lambda p_, l_: key0[(p_, l_)])
# слой: ключ (точка, метка, время) — события разных времён в одной точке различаются временем
lay_keys = {}
for c_val in np.unique(np.round(ec1, 6)):
    m_ = np.abs(np.round(ec1, 6) - c_val) < 1e-9; lay_keys[float(c_val)] = {(int(p_), int(l_)): i for i, (p_, l_) in enumerate(zip(ep1[m_], el1[m_]))}
    for i_, (p_, l_) in zip(np.nonzero(m_)[0], zip(ep1[m_], el1[m_])): lay_keys[float(c_val)][(int(p_), int(l_))] = int(i_)
B1 = {}
for c_val, kmap in lay_keys.items():
    m_ = np.abs(np.round(ec1, 6) - c_val) < 1e-9; sub = sector_basis_from_orbits(n1, np.where(m_, ep1, -1), np.where(m_, el1, -1), lambda p_, l_: kmap[(p_, l_)])
    for kk, Bk in sub.items(): B1[kk] = Bk if kk not in B1 else sp.hstack([B1[kk], Bk]).tocsr()

print('секторов: срез %d (размеры %d … %d), слой %d (%d … %d)   %.0f с' % (len(B0), min(b.shape[1] for b in B0.values()), max(b.shape[1] for b in B0.values()), len(B1), min(b.shape[1] for b in B1.values()), max(b.shape[1] for b in B1.values()), time.time() - T0), flush=True)
# дома
ab = np.abs(Y); vert = (np.abs(ab - TAU) < 1e-6).all(1); edge = ((np.abs(ab - TAU) < 1e-6).sum(1) == 5) & ((ab < 1e-6).sum(1) == 1)
pock = ((np.abs(ab - TAU) < 1e-6) | (ab < 1e-6)).all(1) & ~vert & ~edge; has1 = (np.abs(ab - 1) < 1e-6).any(1); hasi = (np.abs(ab - 1 / TAU) < 1e-6).any(1)
homes_lab = np.stack([vert, edge, pock, has1 & ~hasi, hasi], 1).astype(float)[el0]            # n0 × 5
depth0 = XP2[ep0]; dbins = sorted(set(np.round(depth0, 3)))
G7_0 = sp.kron(sp.identity(n0), sp.csr_matrix(G7)).tocsr()
def spec_j(kk):
    s_ = [j for j in range(3) if kk[j] in (3, 5)]; return s_[0] if len(s_) == 1 else (-1 if not s_ else 9)
K_F = [sp.kron(F_A[A], sp.identity(d, format='csr'), format='csr') for A in range(9)]
K_G = [sp.kron(sp.identity(n0, format='csr'), sp.csr_matrix(Gam[A]), format='csr') for A in range(9)]
print('kron-матрицы собраны: nnz F⊗1 %d, 1⊗Γ %d   %.0f с' % (K_F[0].nnz, K_G[0].nnz, time.time() - T0), flush=True)
allsv = []; recs = []; zero_rows = 0
for kk, b0 in B0.items():
    if kk not in B1: continue
    b1 = B1[kk]; b1h = b1.conj().T.tocsr(); Gs = np.zeros((b1.shape[1], b0.shape[1]), complex)
    for A in range(9): Gs += (b1h @ (K_F[A] @ (K_G[A] @ b0))).toarray()                      # Σ_A B1† (F_A ⊗ Γ_A) B0 — всё разреженно
    Gs = Gs.astype(np.complex128); d1, d0 = Gs.shape; M = Gs @ Gs.conj().T; w, U = la.eigh((M + M.conj().T) / 2); s = np.sqrt(np.maximum(w, 0))
    zr = int((np.abs(Gs).sum(1) < 1e-9).sum()); zero_rows += zr; nzs = s > 1e-3 * max(s.max(), 1e-30); allsv += list(s[nzs])
    order = np.nonzero(nzs)[0][np.argsort(s[nzs])][:12]
    for q in order:
        v = Gs.conj().T @ U[:, q] / s[q]; vf = b0 @ v; dens = (np.abs(np.asarray(vf).reshape(n0, d)) ** 2).sum(1)
        c7 = float(np.real(np.vdot(vf, G7_0 @ vf))); hm = dens @ homes_lab; dp = [float(dens[np.abs(depth0 - b) < 1e-6].sum()) for b in dbins]
        recs.append((float(s[q]), kk, c7, hm, dp))
allsv = np.sort(np.array(allsv)); med = np.median(allsv)
print('ненулевых сингулярных чисел %d (нулевых строк в секторах %d); медиана %.3f; квантили 1/5/10/25 %%: %.4f %.4f %.4f %.4f   %.0f с' % (len(allsv), zero_rows, med, *np.quantile(allsv, [0.01, 0.05, 0.10, 0.25]), time.time() - T0), flush=True)
vals, cnts = np.unique(np.round(allsv[:600], 4), return_counts=True)
print('низшие ненулевые с кратностями: %s' % ' '.join('%.4f×%d' % (v, n) for v, n in list(zip(vals, cnts))[:40]), flush=True)
h, edges_ = np.histogram(allsv / med, bins=[0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2, 5]); print('гистограмма s/медиана %s: %s' % (' '.join('%g' % x for x in edges_), ' '.join('%d' % x for x in h)), flush=True)
recs.sort(key=lambda r_: r_[0])
print('низшие ненулевые (сектор | вид | Γ₇ | дома вершины/рёбра/ямки/стена/обод | по глубине |x′|² %s):' % ' '.join('%.2f' % b for b in dbins), flush=True)
for s_, kk, c7, hm, dp in recs[:NLOW]:
    print('   s = %.4f (%.3f мед.)  %s  вид %2d  Γ₇ %+.2f  %.2f/%.2f/%.2f/%.2f/%.2f | %s' % (s_, s_ / med, ''.join(map(str, kk)), spec_j(kk), c7, *hm, ' '.join('%.2f' % x for x in dp)), flush=True)
np.savez(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'work', 'order10d_L%g_X%s.npz' % (L, os.environ.get('CENTER', '0'))), s=allsv, recs=np.array([(r_[0], *r_[1], r_[2], *r_[3], *r_[4]) for r_ in recs]))
print('готово   %.0f с' % (time.time() - T0), flush=True)

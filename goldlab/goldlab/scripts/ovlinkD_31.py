"""Д1-тонкий, шаг 2 (журнал `track31-doc` §182): тонкий оператор первого порядка из связей порядка — без Вильсона, без M, без графа «по осям».
G: срез (t = 0, 5917 меток × спинор 8) → слой (связанные события с Δt ≤ TL), G = Σ_связи Γ_a·Δy_a·Δt^(−p) (p = 0 — как §35; p = 2 — «производная»).
Двудольный D = [[0, G†],[G, 0]]: лёгкие частицы — малые сингулярные числа G. Повороты на 90° — точная симметрия (метки и связи) ⇒ разрезаем по секторам (как `sec6_31`).
Печать: низшие сингулярные числа по секторам, вырождения, Γ₇ правых сингулярных векторов на срезе (киральность), где живут лёгкие моды (ямки/стена/край), и виды (сектор k_j ∈ {3,5})."""
import os, sys, math, time, numpy as np, scipy.linalg as la, scipy.sparse as sp
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
from worldgen31 import gammas
from k10_31 import thin_set_r, r_of_rho
T0 = time.time(); TAU = (1 + 5 ** 0.5) / 2
z = np.load(os.path.join(_D, '..', '..', 'work', 'ovlink.npz')); Lf = z['L_from']; Lt = z['L_to']; Y0 = z['Y0']
TL = float(os.environ.get('TL', '1.62')); PW = float(os.environ.get('PW', '0'))
sel = Lt[:, 0] <= TL + 1e-9; Lf = Lf[sel]; Lt = Lt[sel]
n0 = len(Y0); key_l = {}; Ylay = []; Tlay = []
lab_to = np.empty(len(Lt), int)
for q, row in enumerate(Lt):
    k = tuple(np.round(row, 9))
    if k not in key_l: key_l[k] = len(Ylay); Ylay.append(row[1:]); Tlay.append(row[0])
    lab_to[q] = key_l[k]
Ylay = np.array(Ylay); Tlay = np.array(Tlay); n1 = len(Ylay)
print('TL = %.3f, p = %g: связей %d, меток слоя %d (по времени %s)   %.0f с' % (TL, PW, len(Lf), n1, ' '.join('%.3f:%d' % (t, (np.abs(Tlay - t) < 1e-6).sum()) for t in np.unique(np.round(Tlay, 6))), time.time() - T0), flush=True)
G6, _ = gammas(6); G6 = [np.array(g, complex) for g in G6]; d = G6[0].shape[0]
g7 = np.eye(d, dtype=complex)
for g in G6: g7 = g7 @ g
g7 = g7 * (1j ** 3); g7 = g7 / np.sqrt(np.abs((g7 @ g7)[0, 0]))
dy = Ylay[lab_to] - Y0[Lf]; dt = Tlay[lab_to]; wgt = dt ** (-PW)
rows = []; cols = []; vals = []
bi, bj = np.meshgrid(np.arange(d), np.arange(d), indexing='ij'); bi = bi.ravel(); bj = bj.ravel()
for a in range(6):
    m = np.abs(dy[:, a]) > 1e-12
    if not m.any(): continue
    blk_ = G6[a].ravel()
    rows.append((lab_to[m][:, None] * d + bi[None, :]).ravel()); cols.append((Lf[m][:, None] * d + bj[None, :]).ravel())
    vals.append(((dy[m, a] * wgt[m])[:, None] * blk_[None, :]).ravel())
G = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n1 * d, n0 * d))
print('G: %d × %d, ненулевых %d   %.0f с' % (G.shape[0], G.shape[1], G.nnz, time.time() - T0), flush=True)
# повороты: метки (по координатам) и спинор (1 ± Γ_aΓ_b)/√2 — знак выбираем, чтобы G коммутировал: R_L G = G R_S
def rotY(Y, j): Z = Y.copy(); Z[:, 2*j], Z[:, 2*j+1] = -Y[:, 2*j+1], Y[:, 2*j]; return Z
def perm(Y):
    key = {tuple(np.round(v, 9)): i for i, v in enumerate(Y)}; out = []
    for j in range(3):
        Z = rotY(Y, j); out.append(np.array([key[tuple(np.round(v, 9))] for v in Z]))
    return out
p0 = perm(Y0); p1 = perm(np.column_stack([Tlay, Ylay])[:, 1:]) if False else None
# у слоя повороты не смешивают времена: ключ — (t, y)
keyL = {tuple(np.round(np.r_[t, y], 9)): i for i, (t, y) in enumerate(zip(Tlay, Ylay))}
p1 = [np.array([keyL[tuple(np.round(np.r_[t, y], 9))] for t, y in zip(Tlay, rotY(Ylay, j))]) for j in range(3)]
Ss = []; RS = []; RL = []
for j in range(3):
    a, b = 2*j, 2*j+1; best = None
    for sg in (1, -1):
        S = (np.eye(d) + sg * G6[a] @ G6[b]) / np.sqrt(2)
        P0 = sp.csr_matrix((np.ones(n0), (p0[j], np.arange(n0))), shape=(n0, n0)); P1 = sp.csr_matrix((np.ones(n1), (p1[j], np.arange(n1))), shape=(n1, n1))
        R0 = sp.kron(P0, sp.csr_matrix(S)).tocsr(); R1 = sp.kron(P1, sp.csr_matrix(S)).tocsr()
        x = np.random.default_rng(3).normal(size=n0 * d); cm = np.linalg.norm(R1 @ (G @ x) - G @ (R0 @ x)) / np.linalg.norm(G @ x)
        if best is None or cm < best[0]: best = (cm, R0, R1, S)
    print('поворот %d: G коммутирует до %.1e' % (j, best[0]), flush=True); RS.append(best[1]); RL.append(best[2]); Ss.append(best[3])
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
        orb = sorted(orb); seen[orb] = True; idx = np.array([[s_ * d + t for t in range(d)] for s_ in orb]).ravel()
        Rloc = [Rl[j][idx][:, idx].toarray() for j in range(3)]; A = sum(cf[j] * Rloc[j] for j in range(3)); ev, U = la.eig(A)
        grp = {}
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
print('секторов: срез %d, слой %d   %.0f с' % (len(B0), len(B1), time.time() - T0), flush=True)
G7_0 = sp.kron(sp.identity(n0), sp.csr_matrix(g7)).tocsr()
res = []
for kk, b0 in B0.items():
    if kk not in B1:
        res.append((0.0, kk, b0.shape[1], 'нет слоя', None)); continue
    Gs = (B1[kk].conj().T @ (G @ b0)).toarray(); U_, s_, Vh = la.svd(Gs, full_matrices=True)
    s_full = np.zeros(b0.shape[1]); s_full[:len(s_)] = s_; o = np.argsort(s_full)
    for q in o[:4]:
        v = b0 @ Vh.conj().T[:, q]; c7 = float(np.real(v.conj() @ (G7_0 @ v)))
        res.append((s_full[q], kk, b0.shape[1], c7, v))
res.sort(key=lambda r_: r_[0])
if os.environ.get('NZ'):                                                         # ненулевая часть: сверх кинематических нулей (разница размеров сектора)
    tot_z = tot_k = 0; nzl = []; rows_ = []
    for kk, b0 in B0.items():
        if kk not in B1: tot_z += b0.shape[1]; tot_k += b0.shape[1]; continue
        Gs = (B1[kk].conj().T @ (G @ b0)).toarray(); s_ = la.svdvals(Gs); kin = max(0, b0.shape[1] - B1[kk].shape[1])
        nz_ = int((s_ < 1e-9).sum()) + kin; tot_z += nz_; tot_k += kin; nzv = np.sort(s_[s_ >= 1e-9])
        rows_.append((kk, b0.shape[1], B1[kk].shape[1], kin, nz_ - kin, nzv[:3])); nzl += [(x, kk) for x in nzv[:6]]
    nzl.sort(); med = np.median([x for x, _ in nzl])
    print('NZ: нулей всего %d, из них кинематических (разница размеров) %d, сверх — %d' % (tot_z, tot_k, tot_z - tot_k), flush=True)
    print('NZ: сектора с нулями сверх кинематики: %s' % [(''.join(map(str, r_[0])), r_[4]) for r_ in rows_ if r_[4] > 0][:20], flush=True)
    print('NZ: низшие ненулевые (сектор): %s' % '  '.join('%.4f[%s]' % (x, ''.join(map(str, kk))) for x, kk in nzl[:32]), flush=True)
    allnz = np.sort(np.concatenate([np.sort(la.svdvals((B1[kk].conj().T @ (G @ b0)).toarray())) for kk, b0 in B0.items() if kk in B1]))
    allnz = allnz[allnz > 1e-9]; h_, _ = np.histogram(allnz / allnz.max(), bins=10, range=(0, 1))
    print('NZ: ненулевых %d, гистограмма s/max %s; низшие 16 по всем: %s' % (len(allnz), ' '.join(map(str, h_)), ' '.join('%.4f' % x for x in allnz[:16])), flush=True)
smax = max(r_[0] for r_ in res)
print('низшие сингулярные числа G (по секторам; Γ₇ на срезе): %s' % '  '.join('%.4f[%s|%+.2f]' % (r_[0], ''.join(map(str, r_[1])), r_[3] if isinstance(r_[3], float) else 9) for r_ in res[:40]), flush=True)
def spec_j(kk):
    s_ = [j for j in range(3) if kk[j] in (3, 5)]; return s_[0] if len(s_) == 1 else -1
from collections import Counter
low = [r_ for r_ in res if r_[0] < float(os.environ.get('CUT', '0.05')) * (res[len(res) // 2][0] or 1)]
print('лёгких (< %.2f медианы): %d; по видам %s' % (float(os.environ.get('CUT', '0.05')), len(low), dict(Counter(spec_j(r_[1]) for r_ in low))), flush=True)
c, cp = None, None
_, c, cp, I0_, w0_ = thin_set_r(r_of_rho(0.24)); Q0 = (cp[I0_] ** 2).sum(1)
for r_ in res[:12]:
    if r_[4] is None: continue
    p = (np.abs(r_[4].reshape(n0, d)) ** 2).sum(1); ab = np.abs(Y0)
    vert = (np.abs(ab - TAU) < 1e-6).all(1); edge = ((np.abs(ab - TAU) < 1e-6).sum(1) == 5) & ((ab < 1e-6).sum(1) == 1); has1 = (np.abs(ab - 1) < 1e-6).any(1); hasi = (np.abs(ab - 1 / TAU) < 1e-6).any(1)
    print('   s = %.4f сектор %s вид %s Γ₇ %+.2f: вес — вершины %.2f, рёбра %.2f, «стена» (есть ±1) %.2f, край (есть ±τ⁻¹) %.2f' % (r_[0], ''.join(map(str, r_[1])), spec_j(r_[1]), r_[3], p[vert].sum(), p[edge].sum(), p[has1 & ~hasi].sum(), p[hasi].sum()), flush=True)
print('Д1-тонкий шаг 2: готово   %.0f с' % (time.time() - T0))

"""К7и-6: «одна частичка по кусочкам» — тонкий оператор шести осей, разрезанный по точным зарядам поворотов на 90° в трёх плоскостях (64 независимых сектора, ~740
состояний каждый), полный спектр без приближений; матрица масс тройки во втором порядке по полю Q_j = y_{2j}·y_{2j+1}·Γ₇ (нечётному при повороте в своей плоскости)
и энергия моря при разных направлениях поля (журнал `track31-doc` §139).
Сектор — общие собственные векторы R₀, R₁, R₂ (R_j: метки (y_{2j}, y_{2j+1}) → (−y_{2j+1}, y_{2j}) и спинор (1 ± Γ_aΓ_b)/√2); строятся по орбитам меток: на каждой орбите —
малая плотная задача. Q_j переводит сектор (k_j) в (k_j + 4) — второй порядок считается точно по полному спектру нужных секторов."""
import os, sys, time, itertools, numpy as np, scipy.linalg as la, scipy.sparse as sp, scipy.optimize as so
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from k10_31 import thin_set
from k10b_31 import dirac
from worldgen31 import gammas
T0 = time.time(); eb = 0.01
from k10_31 import thin_set_r
r, c, cp, I, w = (thin_set_r(float(os.environ['RTHIN'])) if os.environ.get('RTHIN') else thin_set(0.24)); H0, G7, d = dirac(c, I, w, float(os.environ.get('WR', '1.0'))); Y = c[I]; n = len(I); N = n * d   # RTHIN — радиус тонкого окна события (§180)
Pp = sum(Y[:, 2*j]**2 * Y[:, 2*j+1]**2 for j in range(3)); Pp = Pp - Pp.mean(); Vp = (sp.kron(sp.diags(Pp), sp.identity(d)) @ G7).tocsr()
Qx = [(sp.kron(sp.diags(Y[:, 2*j] * Y[:, 2*j+1]), sp.identity(d)) @ G7).tocsr() for j in range(3)]
G, _ = gammas(6); G = [np.array(g, complex) for g in G]
key = {tuple(v): i for i, v in enumerate(I)}; m = len(c); neg = {q: int(np.argmin(np.abs(c + c[q]))) for q in range(m)}
H = (H0 - 11.72 * G7 - eb * Vp).tocsr(); maps = []; Ss = []; Rs = []
for j in range(3):
    a, b = 2*j, 2*j + 1; mp = np.empty(n, int)
    for i, v in enumerate(I):
        u = list(v); u[a] = neg[v[b]]; u[b] = v[a]; mp[i] = key[tuple(u)]
    Pm = sp.csr_matrix((np.ones(n), (mp, np.arange(n))), shape=(n, n)); best = None
    for sg in (1, -1):
        S = (np.eye(d) + sg * G[a] @ G[b]) / np.sqrt(2); Rm = sp.kron(Pm, sp.csr_matrix(S)).tocsr()
        x = np.random.default_rng(5).normal(size=N); cm = np.linalg.norm(Rm @ (H @ x) - H @ (Rm @ x)) / np.linalg.norm(H @ x)
        if best is None or cm < best[0]: best = (cm, Rm, S)
    maps.append(mp); Ss.append(best[2]); Rs.append(best[1]); print('R_%d коммутирует с H до %.1e' % (j, best[0]), flush=True)
# орбиты меток под группой поворотов
seen = np.zeros(n, bool); orbits = []
for i in range(n):
    if seen[i]: continue
    orb = {i}; fr = [i]
    while fr:
        x = fr.pop();
        for mp in maps:
            y = int(mp[x])
            if y not in orb: orb.add(y); fr.append(y)
    orb = sorted(orb); seen[orb] = True; orbits.append(orb)
print('орбит меток: %d (размеры %s)' % (len(orbits), sorted(set(len(o) for o in orbits))), flush=True)
cols = {}
rng = np.random.default_rng(11); cf = rng.normal(size=3) + 1j * rng.normal(size=3)
for orb in orbits:
    idx = np.array([[s_ * d + t for t in range(d)] for s_ in orb]).ravel()
    Rl = [Rs[j][idx][:, idx].toarray() for j in range(3)]
    A = sum(cf[j] * Rl[j] for j in range(3)); ev, U = la.eig(A); grp = {}
    for q in range(U.shape[1]):
        u = U[:, q]; kk = tuple(int(np.round(np.angle(u.conj() @ Rl[j] @ u / (u.conj() @ u)) / (np.pi / 4))) % 8 for j in range(3))
        grp.setdefault(kk, []).append(u)
    for kk, us in grp.items():                                        # ортонормировка внутри орбиты (носители разных орбит не пересекаются)
        Qo, Ro = np.linalg.qr(np.array(us).T); rk = int((np.abs(np.diag(Ro)) > 1e-9).sum())
        for q in range(rk): cols.setdefault(kk, []).append((idx, Qo[:, q]))
Bs = {}
for kk, lst in cols.items():
    R_ = []; C_ = []; V_ = []
    for ci, (idx, u) in enumerate(lst): R_.append(idx); C_.append(np.full(len(idx), ci)); V_.append(u)
    Bs[kk] = sp.csr_matrix((np.concatenate(V_), (np.concatenate(R_), np.concatenate(C_))), shape=(N, len(lst)))
print('секторов %d, размеры %d … %d (всего %d из %d); ортонормированность %.1e   %.0f с' % (len(Bs), min(b.shape[1] for b in Bs.values()), max(b.shape[1] for b in Bs.values()), sum(b.shape[1] for b in Bs.values()), N, max(np.abs((b.conj().T @ b).toarray() - np.eye(b.shape[1])).max() for b in list(Bs.values())[:4]), time.time() - T0), flush=True)
blk = {}
for kk, B in Bs.items():
    blk[kk] = tuple((B.conj().T @ (X @ B)).toarray() for X in (H0, G7, Vp))
kk0 = list(Bs)[0]; kk1 = list(Bs)[1]; leak = np.abs((Bs[kk0].conj().T @ (H @ Bs[kk1])).toarray()).max(); print('связь разных секторов (должна быть 0): %.1e' % leak, flush=True)
def spec(M, sectors=None):
    out = {}
    for kk in (sectors or blk):
        h0, g7, vp = blk[kk]; Hs = h0 - M * g7 - eb * vp; out[kk] = la.eigh((Hs + Hs.conj().T) / 2)
    return out
# нуль тройки: виды тройки — секторы с k_j ∈ {3, 5} ровно в одной плоскости
trip = [kk for kk in blk if sum(x in (3, 5) for x in kk) == 1]
fmin = lambda M: min(np.abs(e[0]).min() for e in spec(M, trip).values())
Mt = so.minimize_scalar(fmin, bounds=(11.70, 11.74), method='bounded', options={'xatol': 1e-9}).x
S0 = spec(Mt); allev = np.sort(np.abs(np.concatenate([e[0] for e in S0.values()])))
print('нуль тройки M = %.6f; низшие |λ| полного спектра: %s' % (Mt, ' '.join('%.2e' % x for x in allev[:30])), flush=True)
zero = {kk: np.where(np.abs(S0[kk][0]) < 1e-6)[0] for kk in blk}; nz = {kk: len(v) for kk, v in zero.items() if len(v)}
print('секторы с нулевыми модами (заряды в единицах π/4): %s' % nz, flush=True)
# второй порядок для вида 0: сектора с k₀ ∈ {3,5}, k₁, k₂ ∈ {1,7}
sp0 = [kk for kk in nz if kk[0] in (3, 5) and kk[1] in (1, 7) and kk[2] in (1, 7)]
def vec(kk, i): return Bs[kk] @ S0[kk][1][:, i]
def Rapply(x, kk):                                      # точное R = Σ_{n ∉ нули} |n⟩⟨n| / λ_n в секторе kk
    e, U = S0[kk]; B = Bs[kk]; c_ = U.conj().T @ (B.conj().T @ x); keep = np.abs(e) > 1e-6
    return B @ (U[:, keep] @ (c_[keep] / e[keep]))
def sh(kk, j): kk = list(kk); kk[j] = (kk[j] + 4) % 8; return tuple(kk)
coef = {}
for l in range(3):
    vals = []
    for kk in sp0:
        for i in zero[kk]:
            v = vec(kk, i); x = Qx[l] @ v; vals.append(-np.real(np.vdot(x, Rapply(x, sh(kk, l)))))
    coef[l] = np.array(vals)
    print('второй порядок, поле в плоскости %d, на 8 модах вида 0: %s' % (l, ' '.join('%+.4f' % x for x in coef[l])), flush=True)
al = coef[0]; be = coef[1]
# связь вида 0 с видом 1 через g₀g₁: ⟨e₁|Q₁ R Q₀|e₀⟩
sp1 = [kk for kk in nz if kk[1] in (3, 5) and kk[0] in (1, 7) and kk[2] in (1, 7)]
gam = []
for k0 in sp0:
    for i in zero[k0]:
        x0 = Rapply(Qx[0] @ vec(k0, i), sh(k0, 0))
        for k1 in sp1:
            if sh(k1, 1) != sh(k0, 0): continue
            for i1 in zero[k1]: gam.append(abs(np.vdot(Qx[1] @ vec(k1, i1), x0)))
gam = np.array(gam) if gam else np.zeros(1)
print('связь видов γ: наибольший |⟨e₁|Q₁RQ₀|e₀⟩| = %.4f (пар с ненулевым: %d)' % (gam.max(), int((gam > 1e-6).sum())), flush=True)
print('К7и-6-итог. α (своя плоскость) = %.4f ± %.4f; β (чужая) = %.4f ± %.4f; γ (связь) = %.4f; β/α = %.3f, γ/α = %.3f   %.0f с'
      % (np.abs(al).mean(), np.abs(al).std(), np.abs(be).mean(), np.abs(be).std(), gam.max(), np.abs(be).mean() / np.abs(al).mean(), gam.max() / np.abs(al).mean(), time.time() - T0), flush=True)

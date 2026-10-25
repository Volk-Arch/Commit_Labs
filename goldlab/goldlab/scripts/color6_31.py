"""К7ж: номер поколения — не цвет? и различает ли плоскости сама проекция 10 → 4 + 6? (журнал `track31-doc` §137).
(А) Цвет — SU(3) ⊂ SU(4) = Spin(6), вращения тонкого спинора на каждой метке (Σ_ab = −(i/4)[Γ_a, Γ_b]), сохраняющие комплексную структуру J (спаривание осей 01, 23, 45).
    Проектируем все 15 генераторов на тройку (24 моды, 6 осей, ε = 0.01, M = 11.7195): доля, которая остаётся в тройке, и доля, которая переводит вид i в вид j ≠ i.
    Если бы поколение было цветом, цветовые генераторы перемешивали бы виды; если поколение — «аромат», они действуют внутри каждого вида одинаково.
(Б) Симметрия перестановок тонких осей у всего построения: множество меток окна, веса, оператор — переходят ли в себя при перестановке плоскостей и повороте на 90° в плоскости."""
import os, sys, time, itertools, numpy as np, scipy.linalg as la, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from k10_31 import thin_set
from k10b_31 import dirac, edges
from worldgen31 import gammas
T0 = time.time(); eps = 0.01; M = 11.7195
r, c, cp, I, w = thin_set(0.24); H0, G7, d = dirac(c, I, w, 1.0); Y = c[I]; n = len(I)
P = sum(Y[:, 2*j]**2 * Y[:, 2*j+1]**2 for j in range(3)); P = P - P.mean(); Vp = (sp.kron(sp.diags(P), sp.identity(d)) @ G7).tocsr()
H = (H0 - M*G7 - eps*Vp).tocsr()
# ---------- (Б) симметрия построения ----------
key = {tuple(v): i for i, v in enumerate(I)}; m = len(c); neg = {k: int(np.argmin(np.abs(c + c[k]))) for k in range(m)}
def site_map(perm, flip):
    out = np.empty(n, int)
    for i, v in enumerate(I):
        u = [v[perm[a]] for a in range(6)]
        for a in flip: u[a] = neg[u[a]]
        j = key.get(tuple(u)); out[i] = -1 if j is None else j
    return out
tests = {'обмен плоскостей 0 ↔ 1': ([2, 3, 0, 1, 4, 5], []), 'цикл плоскостей 0 → 1 → 2': ([4, 5, 0, 1, 2, 3], []),
         'поворот 90° в плоскости 0': ([1, 0, 2, 3, 4, 5], [0]), 'обмен осей разных плоскостей 1 ↔ 2': ([0, 2, 1, 3, 4, 5], [])}
for nm, (pm, fl) in tests.items():
    mp = site_map(pm, fl); ok = (mp >= 0).all() and len(set(mp)) == n
    dw = float(np.max(np.abs(w[mp] - w))) if ok else float('nan'); dP = float(np.max(np.abs(P[mp] - P))) if ok else float('nan')
    print('(Б) %s: метки окна → в себя %s; веса меняются на %.1e; член спаривания на %.1e' % (nm, 'да' if ok else 'НЕТ', dw, dP), flush=True)
# ---------- тройка и её виды ----------
X = np.load(os.environ.get('WARM', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'work', 'k7c6_Xe.npy'))); Q, _ = np.linalg.qr(X)
A = Q.conj().T @ (H @ Q); A = (A + A.conj().T)/2; ev, U = la.eigh(A); o = np.argsort(np.abs(ev)); V = Q @ U[:, o[:24]]
E = edges(c, I); hops = []
for ax in range(6):
    R = []; C = []
    for i, j, a_, h in E:
        if a_ == ax: R += [i, j]; C += [j, i]
    hops.append(sp.kron(sp.csr_matrix((np.ones(len(R)), (R, C)), shape=(n, n)), sp.identity(d)).tocsr())
B = [V.conj().T @ ((hops[2*j] + hops[2*j+1]) @ V) for j in range(3)]; B = [(b + b.conj().T)/2 for b in B]
rng = np.random.default_rng(1); _, W = la.eigh(sum(rng.normal()*b for b in B)); Z = V @ W
lab = np.array([int(np.argmin([np.real(W[:, k].conj() @ B[j] @ W[:, k]) for j in range(3)])) for k in range(24)])
print('мод на вид:', np.bincount(lab, minlength=3).tolist(), flush=True)
Pi = [np.diag((lab == j).astype(float)) for j in range(3)]
# ---------- (А) спиновые генераторы на тройке ----------
G, _ = gammas(6); G = [np.array(g, complex) for g in G]
Sig = {(a, b): -0.25j * (G[a] @ G[b] - G[b] @ G[a]) for a in range(6) for b in range(a + 1, 6)}
Jsp = Sig[(0, 1)] + Sig[(2, 3)] + Sig[(4, 5)]
keys = list(Sig); Mc = np.array([(Sig[k] @ Jsp - Jsp @ Sig[k]).ravel() for k in keys]).T     # коммутант J в so(6): u(3) (вещественные коэффициенты)
Mlin = np.vstack([Mc.real, Mc.imag]); _, s, Vh = la.svd(Mlin); null = Vh[np.sum(s > 1e-9):]
u3 = [sum(cf * Sig[k] for cf, k in zip(vec, keys)) for vec in null]; u3 = [(g + g.conj().T)/2 for g in u3]
# su(3): ортогональное к J дополнение в u(3)
su3 = []
for g in u3:
    g = g - np.trace(g @ Jsp).real / np.trace(Jsp @ Jsp).real * Jsp
    for h in su3: g = g - np.trace(g @ h).real / np.trace(h @ h).real * h
    if np.linalg.norm(g) > 1e-8: su3.append(g)
print('размерности: u(3) = %d, su(3) = %d' % (len(u3), len(su3)), flush=True)
def measure(g):
    Gs = sp.kron(sp.identity(n), sp.csr_matrix(g)).tocsr(); GZ = Gs @ Z; S = Z.conj().T @ GZ
    keep = np.linalg.norm(S)**2 / np.linalg.norm(GZ)**2
    off = sum(np.linalg.norm(Pi[i] @ S @ Pi[j])**2 for i in range(3) for j in range(3) if i != j) / max(np.linalg.norm(S)**2, 1e-30)
    blocks = [S[np.ix_(lab == j, lab == j)] for j in range(3)]
    sv = [np.sort(np.abs(la.eigvalsh((b + b.conj().T)/2))) for b in blocks]
    same = max(float(np.max(np.abs(sv[j] - sv[0]))) for j in range(3))
    return keep, off, same
rows = {'su(3) — цвет': su3, 'U(1) из J (B − L)': [Jsp], 'остальные 6 (SU(4)/U(3): кварк ↔ лептон)': None}
others = []
for k in keys:
    g = Sig[k].copy()
    for h in u3: g = g - np.trace(g @ h).real / np.trace(h @ h).real * h
    for h in others: g = g - np.trace(g @ h).real / np.trace(h @ h).real * h
    if np.linalg.norm(g) > 1e-8: others.append(g)
rows['остальные 6 (SU(4)/U(3): кварк ↔ лептон)'] = others
res = {}
for nm, gs in rows.items():
    v = np.array([measure(g) for g in gs]); res[nm] = v.mean(0)
    print('(А) %s: %d генераторов; остаётся в тройке %.3f; переводит вид в другой вид %.4f; спектр одинаков у трёх видов до %.1e' % (nm, len(gs), *v.mean(0)), flush=True)
# ---------- (В) дискретные заряды: поворот на 90° в каждой плоскости (метки + спинор) ----------
Rs = []
for j in range(3):
    a, b = 2*j, 2*j + 1; mp = np.empty(n, int)
    for i, v in enumerate(I):
        u = list(v); u[a] = neg[v[b]]; u[b] = v[a]; mp[i] = key[tuple(u)]
    Pm = sp.csr_matrix((np.ones(n), (mp, np.arange(n))), shape=(n, n))
    best = None
    for sg in (1, -1):
        Sp = (np.eye(d) + sg * G[a] @ G[b]) / np.sqrt(2); Rm = sp.kron(Pm, sp.csr_matrix(Sp)).tocsr()
        x = np.random.default_rng(5).normal(size=n*d); cm = np.linalg.norm(Rm @ (H @ x) - H @ (Rm @ x)) / np.linalg.norm(H @ x)
        if best is None or cm < best[0]: best = (cm, Rm, Sp)
    Rs.append(best[1]); print('(В) поворот 90° в плоскости %d: коммутирует с оператором до %.1e' % (j, best[0]), flush=True)
Rz = [Z.conj().T @ (R @ Z) for R in Rs]
mix = max(np.linalg.norm(Pi[i] @ Rz[k] @ Pi[jj]) for k in range(3) for i in range(3) for jj in range(3) if i != jj)
print('(В) повороты не перемешивают виды: наибольший внедиагональный блок %.1e' % mix, flush=True)
Cmb = sum((k + 1.7) * Rz[k] for k in range(3)); _, Wc = la.eig(Cmb)
Wc, _ = np.linalg.qr(Wc)
ch = []
for kk in range(24):
    x = Wc[:, kk]; ch.append(tuple(int(np.round(np.angle(x.conj() @ Rz[q] @ x) / (np.pi / 4))) % 8 for q in range(3)))
lab2 = [int(np.argmax([np.linalg.norm(Pi[j] @ Wc[:, kk]) for j in range(3)])) for kk in range(24)]
full = 0; ref = sorted(tuple(x) for x in itertools.product((-1, 1), repeat=3))
for j in range(3):
    raw = sorted(ch[kk] for kk in range(24) if lab2[kk] == j)
    spin = sorted(tuple(((q[l] - (4 if l == j else 0) + 4) % 8) - 4 for l in range(3)) for q in raw)          # снимаем орбитальный знак −1 = e^{iπ} в своей плоскости
    print('(В) вид %d: заряды (k₀, k₁, k₂) поворотов, в единицах π/4: %s' % (j, raw), flush=True)
    print('      без орбитального знака своей плоскости (спинорные веса ±1 = ±½·π/2): %s' % spin, flush=True); full += int(spin == ref)
symok = all((site_map(pm, fl) >= 0).all() for pm, fl in tests.values())
print('К7ж-итог. видов с полным набором 8 спинорных весов (кварк трёх цветов + лептон): %d из 3; повороты перемешивают виды %.1e; построение симметрично по плоскостям: %s; цвет (только спинор) перемешивает поколения %.3f   %.0f с' % (full, mix, 'да' if symok else 'нет', res['su(3) — цвет'][1], time.time() - T0))

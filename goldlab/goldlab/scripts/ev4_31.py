"""Д1-10D-кинетика, калибровка метрологии на настоящих событиях (журнал `track31-doc` §146). Уменьшенная модель: плоскость конуса — 2 толстые оси (кристалл Z[τ]² с круглым
окном в тени, центр (½, ½) — точный поворот на 90° вокруг не-события), 2 тонкие оси (золотой алфавит, r = 1.7654), 2 поперечные толстые — решёточные импульсы. Событие (x, ℓ) есть,
если |x′ − (½,½)|² + Q_ℓ < r² (шар в тени по всем осям) ⇒ плотность метки в плоскости ∝ r² − Q_ℓ (у 4 толстых было бы (r² − Q)² = w).
Кинетика — лапласиан МКЭ (линейные элементы) на 4-мерной триангуляции Делоне событий (2 толстые + 2 тонкие, метрика мира) — без выбора «решётка × тонкий граф».
Конус: k копий первой четверти по толстым осям (поворот не трогает тонкие). 1/G = −8π·(ΔF₃ − ΔF₅)/π, F = ½⟨Σ ln(μ + p̂² + m²)⟩_p.
Варианты: R — настоящая плотность по меткам; U — все метки с плотностью центральной (как §144); M — все метки с одинаковой СРЕДНЕЙ плотностью. Если R ≈ M — поле видит
среднюю плотность всех событий (метки перемешиваются тонкими прыжками), если R ≈ «по слоям» — каждая метка со своим шагом (§145)."""
import os, sys, math, time, numpy as np, scipy.linalg as la, scipy.sparse as sp
from scipy.spatial import Delaunay
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.core import numbers
T0 = time.time(); KT = int(os.environ.get('KT', '2')); rW = 1.7654; Rc = float(os.environ.get('RC', '5')); Np = int(os.environ.get('NP', '16')); mass = float(os.environ.get('MASS', '0.05'))
ct, ctp = numbers(-rW, rW, -rW, rW); o = np.argsort(ct); ct, ctp = ct[o], ctp[o]
import itertools
labs = [t for t in itertools.product(range(len(ct)), repeat=KT) if sum(ctp[a] ** 2 for a in t) < rW * rW]
DMEAN = float(np.mean([rW * rW - sum(ctp[a] ** 2 for a in t) for t in labs]))          # вариант M: все метки с одинаковой средней плотностью
def events(variant):
    pts = []; lab = []
    for li, t in enumerate(labs):
        Q = sum(ctp[a] ** 2 for a in t); rho2 = (rW * rW - Q) if variant == 'R' else (rW * rW if variant == 'U' else DMEAN); rho = math.sqrt(rho2)
        c, cp = numbers(-Rc - 2, Rc + 2, 0.5 - rho, 0.5 + rho)
        I, J = np.nonzero((cp[:, None] - 0.5) ** 2 + (cp[None, :] - 0.5) ** 2 < rho2)
        X = np.column_stack([c[I] - 0.5, c[J] - 0.5]); X = X[np.hypot(X[:, 0], X[:, 1]) <= Rc + 1.5]
        for x in X: pts.append((x[0], x[1], *[ct[a] for a in t])); lab.append(li)
    return np.array(pts), np.array(lab)
def fem(P):
    tri = Delaunay(P); n = len(P); rows = []; cols = []; vals = []; Mv = np.zeros(n)
    for s in tri.simplices:
        V = P[s]; E = (V[1:] - V[0]).T; det = np.linalg.det(E)
        if abs(det) < 1e-12: continue
        dm = P.shape[1]; vol = abs(det) / math.factorial(dm); Gi = np.linalg.inv(E)    # градиенты барицентрических: строки Gi — ∇λ₁..d, ∇λ₀ = −Σ
        g = np.vstack([-Gi.sum(0), Gi]); Kl = vol * (g @ g.T)
        for a in range(dm + 1):
            Mv[s[a]] += vol / (dm + 1)
            for b in range(dm + 1): rows.append(s[a]); cols.append(s[b]); vals.append(Kl[a, b])
    return sp.csr_matrix((vals, (rows, cols)), shape=(n, n)), Mv
def cone_mats(P, K, Mv, k, inner):
    q = np.floor(np.mod(np.arctan2(P[:, 1], P[:, 0]), 2 * np.pi) / (np.pi / 2) + 1e-9).astype(int) % 4
    key = {tuple(np.round(p, 7)): i for i, p in enumerate(P)}
    Q1 = np.nonzero((q == 0) & inner)[0]; pos = {s: t for t, s in enumerate(Q1)}; n1 = len(Q1); N = k * n1
    Kc = np.zeros((N, N)); Kd = K.tocoo(); missing = 0
    for i, j, v in zip(Kd.row, Kd.col, Kd.data):
        if i == j or not inner[i]: continue
        if not inner[j]: continue                                                       # Дирихле снаружи: диагональ уже содержит связь
        qi, qj = q[i], q[j]
        if qi == 0 and qj == 0:
            for a in range(k): Kc[a * n1 + pos[i], a * n1 + pos[j]] += v
        elif qi == 0 and qj == 1:
            t = key.get(tuple(np.round([P[j, 1], -P[j, 0], *P[j, 2:]], 7)))
            if t is None or t not in pos: missing += 1; continue
            for a in range(k): Kc[a * n1 + pos[i], ((a + 1) % k) * n1 + pos[t]] += v; Kc[((a + 1) % k) * n1 + pos[t], a * n1 + pos[i]] += v
    dg = np.asarray(K.diagonal())
    for a in range(k):
        for s in Q1: Kc[a * n1 + pos[s], a * n1 + pos[s]] = dg[s]
    Mc = np.tile(Mv[Q1], k); s_ = 1 / np.sqrt(Mc)
    return s_[:, None] * Kc * s_[None, :], missing
def Ginv(variant):
    P, lab = events(variant); K, Mv = fem(P); inner = np.hypot(P[:, 0], P[:, 1]) <= Rc
    sT = (inner.sum() / (math.pi * Rc ** 2)) ** -0.5 if os.environ.get('TSCALE', '1') == '1' else 1.0          # поперечный шаг = средний шаг событий в плоскости (4D-согласованно)
    pq = 2 * np.pi * (np.arange(Np) + 0.5) / Np; lamp = ((4 * np.sin(pq / 2) ** 2)[:, None] + (4 * np.sin(pq / 2) ** 2)[None, :]).ravel() / sT ** 2
    F = {}
    for k in (3, 4, 5):
        A, miss = cone_mats(P, K, Mv, k, inner); mu = la.eigvalsh((A + A.T) / 2)
        F[k] = 0.5 * np.mean(np.log(np.clip(mu, 0, None)[:, None] + lamp[None, :] + mass ** 2).sum(0))
    d3 = F[3] - 0.75 * F[4]; d5 = F[5] - 1.25 * F[4]; g = 8 * math.pi * (-(d3 - d5) / math.pi)
    nin = int(inner.sum()); dens = nin / (math.pi * Rc ** 2)
    print('вариант %s: событий %d (в круге %d, плотность в плоскости %.2f на ед.²); 1/G (на поле, в ед. мира⁻²; поперечный шаг — средний шаг событий) = %.4f; на событие плоскости: %.4f   %.0f с'
          % (variant, len(P), nin, dens, g, g / dens, time.time() - T0), flush=True)
    return g, dens
gR, dR = Ginv('R'); gU, dU = Ginv('U'); gM, dM = Ginv('M')
dd = np.array([rW * rW - sum(ctp[a] ** 2 for a in t) for t in labs]); dc = rW * rW
print('Д1-10D-итог. меток %d; 1/G: R/U = %.3f, M/U = %.3f, R/M = %.3f; правила: «средняя плотность всех событий» √(⟨d⟩/d_c) = %.3f, «по слоям, p ∝ d» = %.3f, «по слоям, p равномерно» = %.3f' % (len(labs), gR / gU, gM / gU, gR / gM, math.sqrt(dd.mean() / dc), (dd ** 1.5).sum() / dd.sum() / dc ** 0.5, (dd ** 0.5).mean() / dc ** 0.5))

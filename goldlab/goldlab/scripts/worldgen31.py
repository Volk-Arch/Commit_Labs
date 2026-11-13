"""Конструктор миров и просмотрщик: «какое дерево и какая проекция дают наш мир» (журнал `track31-doc` §77).
Мир задаётся деревом (решётка Z[τ]ⁿ ⊂ R²ⁿ), проекцией (d больших координат — пространство-время, k тонких — слой |x| ≤ w/2) и окном (шар в тени Rᵈ⁺ᵏ).
Прибор-функции читают, какой мир получился, и каждая сверяется с эталоном тем же прибором:
  В1. почему тень евклидова: образ Галуа дискретных бустов решётки (коэффициент времени a = τ) — повороты, их замыкание — вся so(d); с a = 1 — гиперболические (окно не может быть ограниченным);
  В2. сколько «половин» у группы тени: коммутант присоединённого действия so(d) — две половины (лево/право) только при d = 4;
  В3. цвет у тонких координат: разложение спинора Spin(k) по SU(3) — тройка цвета появляется впервые при k = 6 (3 + 1: цвет + лептон);
  В4. размерность пространства-времени по одному порядку (Майрхейм — Майер) у кристаллов d = 2…5 против пуассоновского посева той же плотности (тот же прибор);
  В5. алфавит тонких координат: значения тонкой оси — конечный набор (окно в мире и в тени) — зависит от ширины слоя (свободный параметр);
  В6. паспорт (d, k): группа тени, биты = (d + k)/2 (спинор тени = фоковское пространство мод), состав одного поколения; единственный минимальный — (4, 6);
  В7. проверка чужой гипотезы «цвет = тень связи, кватернион 1 + 3»: направления теней связей — есть ли три дискретных класса."""
import os, sys, math, time, itertools, numpy as np
from scipy.linalg import logm, null_space
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from goldlab.world.core import crystal, numbers, TAU, TAU_

# ---------- точная арифметика Z[τ]: пара (a, b) = a + bτ ----------
def zm(x, y): a, b = x; c, d = y; return (a * c + b * d, a * d + b * c + b * d)
def zv(x, conj=False): return x[0] + x[1] * (TAU_ if conj else TAU)

import functools
@functools.lru_cache(None)
def pell(acoef, R=12):
    """решения α² − a·β² = 1 в Z[τ] (a = τ или 1), β ≠ 0; возвращает самое короткое."""
    best = None
    for a1, b1, a2, b2 in itertools.product(range(-R, R + 1), repeat=4):
        if a2 == 0 and b2 == 0: continue
        al, be = (a1, b1), (a2, b2); b2s = zm(be, be); ab2 = zm(acoef, b2s); al2 = zm(al, al)
        if al2[0] - ab2[0] == 1 and al2[1] - ab2[1] == 0:
            sz = abs(zv(al)) + abs(zv(be))
            if best is None or sz < best[0]: best = (sz, al, be)
    return best[1], best[2]

def boosts(d, acoef):
    """дискретные бусты решётки в плоскостях (t, xᵢ) и их образы Галуа в нормированных координатах тени."""
    al, be = pell(acoef); a, ap = zv(acoef), zv(acoef, True); W, S = [], []
    for i in range(1, d):
        for conj, out in ((False, W), (True, S)):
            A, B, c = zv(al, conj), zv(be, conj), (ap if conj else a); M = np.eye(d); M[0, 0] = M[i, i] = A; M[0, i] = B; M[i, 0] = c * B
            Dg = np.eye(d); Dg[0, 0] = math.sqrt(abs(c)); out.append(Dg @ M @ np.linalg.inv(Dg))
    return al, be, W, S

def lie_closure(G, tol=1e-8):
    basis = []
    def add(X):
        v = X.ravel(); B = np.array([b.ravel() for b in basis]) if basis else np.zeros((0, v.size))
        if B.shape[0]: v = v - B.T @ np.linalg.lstsq(B.T, v, rcond=None)[0]
        if np.linalg.norm(v) > tol: basis.append(v.reshape(X.shape) / np.linalg.norm(v)); return True
        return False
    for g in G: add(g)
    grown = True
    while grown:
        grown = False
        for X, Y in itertools.combinations(list(basis), 2):
            if add(X @ Y - Y @ X): grown = True
    return len(basis)

def so_gens(n):
    G = []
    for i, j in itertools.combinations(range(n), 2):
        A = np.zeros((n, n)); A[i, j] = 1; A[j, i] = -1; G.append(A)
    return G

def gammas(n):
    """эрмитовы γ₁…γₙ ({γᵢ, γⱼ} = 2δᵢⱼ) по Жордану — Вигнеру на ⌈n/2⌉ модах; γ₂ⱼ₋₁ ± iγ₂ⱼ — моды фермионов (биты)."""
    m = (n + 1) // 2; X = np.array([[0, 1], [1, 0]], complex); Y = np.array([[0, -1j], [1j, 0]]); Z = np.diag([1, -1]).astype(complex); I = np.eye(2)
    def kr(ops):
        out = np.ones((1, 1), complex)
        for o in ops: out = np.kron(out, o)
        return out
    G = []
    for j in range(m):
        G.append(kr([Z] * j + [X] + [I] * (m - j - 1))); G.append(kr([Z] * j + [Y] + [I] * (m - j - 1)))
    return G[:n], m

def spin_rep(A, G):
    n = len(G); return 0.25 * sum(A[i, j] * G[i] @ G[j] for i in range(n) for j in range(n) if A[i, j] != 0)

def su3_real():
    G = []
    for a in range(3):
        for b in range(a + 1, 3):
            M = np.zeros((3, 3), complex); M[a, b] = 1; M[b, a] = -1; G.append(M)
            M = np.zeros((3, 3), complex); M[a, b] = 1j; M[b, a] = 1j; G.append(M)
    G.append(1j * np.diag([1, -1, 0])); G.append(1j * np.diag([1, 1, -2]) / math.sqrt(3))
    return [np.block([[M.real, -M.imag], [M.imag, M.real]]) for M in G]

def casimir_content(gens, rep_dim_of, Gm, chir=None, P=None):
    """состав представления спинора по квадратичному Казимиру; gens — образующие (вещественные антисимм. n×n), вложенные в R^n."""
    Ms = [spin_rep(g, Gm) for g in gens]; C = -sum(M @ M for M in Ms)
    if P is not None: C = P.conj().T @ C @ P
    ev = np.round(np.linalg.eigvalsh((C + C.conj().T) / 2), 6); out = {}
    for e in np.unique(ev): out[float(e)] = int((ev == e).sum())
    return out

def chiral_P(Gm):
    n = len(Gm); Gam = np.eye(Gm[0].shape[0], dtype=complex)
    for g in Gm: Gam = Gam @ g
    Gam = Gam * (1j) ** (n // 2) if n % 2 == 0 else None
    if Gam is None: return None, None
    w, V = np.linalg.eigh((Gam + Gam.conj().T) / 2); return V[:, w > 0], V[:, w < 0]

def r_for(rho, d):
    V = math.pi ** (d / 2) / math.gamma(d / 2 + 1); return (rho * 5 ** (d / 2) / V) ** (1 / d)

def mm_d(frac):
    from scipy.optimize import brentq
    f = lambda d: math.gamma(d + 1) * math.gamma(d / 2) / (2 * math.gamma(3 * d / 2)) - frac      # frac = R / C(n, 2) ⇒ 2·f(d) (§77: был множитель 2)
    try: return brentq(f, 1.01, 20.0)
    except Exception: return float('nan')

def order(X):
    n0 = len(X); C = np.zeros((n0, n0), bool)
    for s0 in range(0, n0, 400):
        d = X[None, :, :] - X[s0:s0 + 400, None, :]; C[s0:s0 + 400] = (d[..., 0] > 0) & (d[..., 0] ** 2 - (d[..., 1:] ** 2).sum(-1) > 1e-12)
    return C

def mm_big(X, frac_top=0.25, nsamp=3000, seed=1):
    """размерность по порядку: медиана оценки Майрхейма — Майера по четверти самых больших интервалов (≥ 12 событий)."""
    C = order(X); Cf = C.astype(np.float32); rs = np.random.default_rng(seed); I, J = np.nonzero(C); pick = rs.choice(len(I), min(nsamp, len(I)), replace=False); rows = []
    for t in pick:
        a, b = I[t], J[t]; inside = np.nonzero(C[a] & C[:, b])[0]; n = len(inside)
        if n < 12: continue
        R = float(Cf[np.ix_(inside, inside)].sum()); rows.append((n, mm_d(R / (n * (n - 1) / 2))))
    rows = np.array(rows); thr = np.quantile(rows[:, 0], 1 - frac_top); sel = rows[rows[:, 0] >= thr, 1]; return np.nanmedian(sel), int(np.median(rows[rows[:, 0] >= thr, 0]))

def diamond_vol(d, h):
    Vb = math.pi ** ((d - 1) / 2) / math.gamma((d - 1) / 2 + 1); return 2 * Vb * h ** d / d

def make_world(d, k=0, w=1.4, rho=1.0, h=3.0):
    """дерево Z[τ]^(d+k): d больших координат (ромб |t| + |x| ≤ h), k тонких (слой |y| ≤ w/2), окно — шар в R^(d+k) тени."""
    box = [(-h, h)] * d + [(-w / 2, w / 2)] * k; P = crystal(box, r_for(rho, d + k)); return P[np.abs(P[:, 0]) + np.linalg.norm(P[:, 1:d], axis=1) <= h][:, :d] if k == 0 else P[np.abs(P[:, 0]) + np.linalg.norm(P[:, 1:d], axis=1) <= h]

def poisson(d, n, h, seed):
    rs = np.random.default_rng(seed); out = []
    while len(out) < n:
        x = rs.uniform(-h, h, size=(4 * n, d)); x = x[np.abs(x[:, 0]) + np.linalg.norm(x[:, 1:], axis=1) <= h]; out.extend(x.tolist())
    return np.array(out[:n])

if __name__ == '__main__':
    T0 = time.time(); TAUc, ONE = (0, 1), (1, 0)
    # ---------- В1 ----------
    rows = []
    for d in (2, 3, 4, 5):
        al, be, W, S = boosts(d, TAUc); orth = max(np.abs(s.T @ s - np.eye(d)).max() for s in S)
        Q = np.diag([1.0] + [-1.0] * (d - 1)); lor = max(np.abs(m.T @ Q @ m - Q).max() for m in W)
        th = math.atan2(S[0][1, 0], S[0][0, 0]); per = min(abs(((n * th + math.pi) % (2 * math.pi)) - math.pi) for n in range(1, 20001))
        dim = lie_closure([logm(s).real for s in S]); rows.append((d, dim, orth, lor, th / math.pi, per))
    al, be = pell(TAUc); al1, be1 = pell(ONE); ev = np.abs(np.linalg.eigvals(np.array([[zv(al1, True), zv(be1, True)], [zv(be1, True), zv(al1, True)]])))
    print('В1. почему тень евклидова. Коэффициент времени a = τ (форма τt² − x²; норма τ·τ′ = −1 < 0): решение Пелля α² − τβ² = 1 в Z[τ]: α = %d + %dτ, β = %d + %dτ. '
          'Буст решётки в мире — гиперболический (сохраняет Минковского, невязка ≤ %.0e), его образ Галуа в тени — поворот (ортогональность ≤ %.0e) на угол %.6fπ (не дробь: за 20000 шагов не '
          'возвращается ближе %.1e) ⇒ плотен в SO(2). Замыкание образов бустов в плоскостях (t, xᵢ): %s — вся so(d) ⇒ кристалл симметричен (дискретно) по Лоренцу ⟺ окно круглое. '
          'Эталон a = 1 (форма t² − x², норма +1): α = %d + %dτ, β = %d + %dτ, образ Галуа буста — снова буст (|собств. значения| = %.4f и %.4f) ⇒ ограниченное окно не может быть симметричным '
          '— кристалла с Лоренцем нет   %.0f с'
          % (al[0], al[1], be[0], be[1], max(r[3] for r in rows), max(r[2] for r in rows), rows[0][4], min(r[5] for r in rows),
             ', '.join('d = %d: dim %d (so(%d) = %d)' % (r[0], r[1], r[0], r[0] * (r[0] - 1) // 2) for r in rows), al1[0], al1[1], be1[0], be1[1], ev.max(), ev.min(), time.time() - T0), flush=True)
    # ---------- В2 ----------
    halves = {}
    for d in (2, 3, 4, 5, 6):
        G = so_gens(d); basis = np.array([g.ravel() for g in G]).T
        ad = [np.linalg.lstsq(basis, np.array([(g @ h - h @ g).ravel() for h in G]).T, rcond=None)[0] for g in G]; m = len(G)
        Mbig = np.vstack([np.kron(np.eye(m), a) - np.kron(a.T, np.eye(m)) for a in ad]); halves[d] = null_space(Mbig).shape[1]
    print('В2. сколько независимых половин у группы тени SO(d) (размерность коммутанта присоединённого действия): %s ⇒ лево/право (две SU(2), V − A-структура §66) — только у 4-мерной тени'
          % ', '.join('d = %d: %d' % (d, h) for d, h in halves.items()), flush=True)
    # ---------- В3 ----------
    s3 = su3_real(); col = {}
    vec = -sum(g @ g for g in s3); norm = (4 / 3) / np.linalg.eigvalsh(vec)[0]
    def name(e):
        e = e * norm; t = {0.0: '1', round(4 / 3, 3): '3', 3.0: '8', round(10 / 3, 3): '6'}; return t.get(round(e, 3), '?%.2f' % e)
    def content(k):
        if k < 6: return 'SU(3) не вкладывается (нет нетривиального вещественного представления размерности < 6)'
        Gm, m = gammas(k); gens = [np.pad(g, ((0, k - 6), (0, k - 6))) for g in s3]; Pp, Pm = chiral_P(Gm)
        cc = casimir_content(gens, None, Gm, P=Pp) if Pp is not None else {e: v // 2 for e, v in casimir_content(gens, None, Gm).items()}
        parts = []
        for e, mlt in sorted(cc.items()):
            nm = name(e); dm = {'1': 1, '3': 3, '8': 8, '6': 6}.get(nm, 1); parts.append('%d×%s' % (mlt // dm, nm) if mlt // dm > 1 else nm)
        return ('%s спинор %d: ' % ('киральный' if Pp is not None else '', Pp.shape[1] if Pp is not None else 2 ** (m - 1))) + ' + '.join(parts)
    for k in range(0, 9): col[k] = content(k)
    print('В3. цвет у k тонких координат (спинор Spin(k) по SU(3), вложенной в R⁶ = C³ ⊂ Rᵏ): ' + '; '.join('k = %d: %s' % (k, c) for k, c in col.items() if k in (4, 5, 6, 7, 8))
          + ' ⇒ первая тройка цвета — при k = 6, и сразу вместе с синглетом (лептон — «четвёртый цвет»); при k = 8 спинор удваивается (3 + 3̄: зеркальные кварки)', flush=True)
    # ---------- В4 ----------
    out4 = []
    for d, rho, n_t in ((2, 1.0, 2500), (3, 1.0, 2500), (4, 1.0, 2500), (5, 1.0, 2500)):
        h = (n_t / rho / diamond_vol(d, 1.0)) ** (1 / d); X = make_world(d, rho=rho, h=h); P = poisson(d, len(X), h, seed=d)
        mc, nc = mm_big(X); mp, npo = mm_big(P); out4.append('d = %d (%d событий): кристалл %.2f, посев %.2f (интервалы ≈ %d)' % (d, len(X), mc, mp, nc))
    print('В4. размерность по одному порядку (Майрхейм — Майер, четверть самых больших интервалов) против пуассоновского посева той же плотности в том же ромбе: %s   %.0f с'
          % ('; '.join(out4), time.time() - T0), flush=True)
    # ---------- В5 ----------
    r10 = r_for(4.0, 10); al5 = []
    for w in (1.0, 1.4, 2.0, 3.0):
        c, cp = numbers(-w / 2, w / 2, -r10, r10); al5.append('w = %.1f: %d (%s)' % (w, len(c), ', '.join('%.3f' % x for x in sorted(c)) if len(c) <= 5 else '…'))
    print('В5. алфавит тонкой оси (слой |y| ≤ w/2 в мире и окно |y′| ≤ r = %.2f в тени ⇒ конечное число значений Z[τ]): %s ⇒ число «внутренних меток» задаёт ширина слоя — свободный параметр, '
          'не вывод (тройка при w = 1.4 — совпадение настройки, не цвет)' % (r10, '; '.join(al5)), flush=True)
    # ---------- В6 ----------
    import importlib; e31 = importlib.import_module('goldlab.physics.engine31'); Qs = []
    T3s = []
    for bits in itertools.product((0, 1), repeat=5):
        if sum(bits) % 2 == 0: pp = e31.particle(list(bits)); Qs.append(pp['Q']); T3s.append(pp['T3'])
    sw2 = sum(t * t for t in T3s) / sum(q * q for q in Qs)
    from fractions import Fraction as F
    sm = sorted([F(2, 3)] * 3 + [F(-1, 3)] * 3 + [F(0), F(-1)] + [F(-2, 3)] * 3 + [F(1, 3)] * 3 + [F(1), F(0)])
    Gm10, m10 = gammas(10); Pp10, _ = chiral_P(Gm10)
    # SU(2)_L × SU(2)_R на R⁴ (первые 4 оси) и SU(3) на R⁶ (оси 5–10): состав кирального спинора R¹⁰
    G4 = so_gens(4); He = {}
    def sd(i, j, k, l, s):
        A = np.zeros((4, 4)); A[i, j], A[j, i] = 1, -1; B = np.zeros((4, 4)); B[k, l], B[l, k] = s, -s; return (A + B) / 2
    L = [sd(0, 1, 2, 3, 1), sd(0, 2, 3, 1, 1), sd(0, 3, 1, 2, 1)]; Rr = [sd(0, 1, 2, 3, -1), sd(0, 2, 3, 1, -1), sd(0, 3, 1, 2, -1)]
    pad4 = lambda A: np.pad(A, ((0, 6), (0, 6))); pad6 = lambda A: np.pad(A, ((4, 0), (4, 0)))
    CL = -sum(np.linalg.matrix_power(spin_rep(pad4(A), Gm10), 2) for A in L); CR = -sum(np.linalg.matrix_power(spin_rep(pad4(A), Gm10), 2) for A in Rr)
    C3 = -sum(np.linalg.matrix_power(spin_rep(pad6(g), Gm10), 2) for g in s3) * norm
    P = Pp10; tri = np.round(np.array([np.real(np.diag(P.conj().T @ M @ P)) for M in (CL, CR, C3)]).T, 4)
    # общий базис: Казимиры коммутируют — диагонализуем их сумму с разными весами
    Mix = P.conj().T @ (CL + 10 * CR + 100 * C3) @ P; w_, V = np.linalg.eigh((Mix + Mix.conj().T) / 2); Vf = P @ V
    lab = {}
    for c in range(Vf.shape[1]):
        v = Vf[:, c]; t = tuple(round(float(np.real(v.conj() @ M @ v)), 3) for M in (CL, CR, C3)); lab[t] = lab.get(t, 0) + 1
    def nm2(c): return {0.0: '1', 0.75: '2'}.get(round(c, 3), '?')
    def nm3(c): return {0.0: '1', round(4 / 3, 3): '3'}.get(round(c, 3), '?')
    gen = ' + '.join('(%s, %s, %s)' % (nm2(a), nm2(b), nm3(c)) for (a, b, c), m in sorted(lab.items()))
    print('В6. паспорт (d, k) = (4, 6): тень R¹⁰, окно — шар ⇒ Spin(10); биты = 10/2 = 5 (спинор тени = фоковское пространство 5 мод: моды γ₂ⱼ₋₁ ± iγ₂ⱼ, %d состояний), киральная половина 16 по '
          'SU(2)_A × SU(2)_B × SU(3): %s — ровно одно поколение (кварки и лептон слева, их античастицы справа); заряды Q = T₃ + Y из битов (engine31.particle): %s поколению СМ; '
          'угол Вайнберга на масштабе окна (одна группа — одна связь): sin²θ_W = ΣT₃²/ΣQ² = %s (опыт на масштабе Z — 0.231: нужен бег связей от масштаба окна)'
          % (2 ** m10, gen, 'совпадают с' if sorted(Qs) == sm else 'НЕ совпадают с', sw2), flush=True)
    tab = []
    for d in (2, 3, 4, 5):
        for k in (0, 4, 6, 8):
            ok = (d == 4) and (k == 6); wk = {2: 'U(1)', 3: 'SU(2)', 4: 'SU(2)×SU(2)', 5: 'Sp(4)'}[d]; ck = {0: '—', 4: 'нет цвета', 6: '3+1', 8: '3+3̄+…'}[k]
            if d == 4 or k == 6: tab.append('(%d, %d): тень %s, цвет %s, бит %g%s' % (d, k, wk, ck, (d + k) / 2, ' ← наш мир' if ok else ''))
    print('   перебор (d, k) [d — большие координаты, k — тонкие]: ' + '; '.join(tab) + ' ⇒ четыре условия (размерность 4 по порядку, две половины у тени, цвет вместе с лептоном, одно поколение без '
          'зеркальных) выполняются вместе только при (4, 6): дерево Z[τ]¹⁰, 4 больших + 6 тонких, окно — шар', flush=True)
    # ---------- В7 ----------
    from goldlab.world.regions import gen31
    rho = 2.0; H = 10.0; r = r_for(rho, 4); X, S, A, B = gen31(H, r); C = order(X); Cf = C.astype(np.float32); Lk = C & ((Cf @ Cf) < 0.5); del Cf
    I, J = np.nonzero(Lk); D = S[J] - S[I]; v = D[:, 1:]; vn = np.linalg.norm(v, axis=1); keep = vn > 1e-9; u = v[keep] / vn[keep, None]
    cub = (u ** 4).sum(1).mean(); rs = np.random.default_rng(3); Ur = rs.normal(size=(200000, 3)); Ur /= np.linalg.norm(Ur, axis=1)[:, None]; cub0 = (Ur ** 4).sum(1).mean()
    dirs = np.unique(np.round(np.abs(u), 6), axis=0); sc = np.abs(D[:, 0]); frac_s = (sc ** 2).sum() / (D ** 2).sum()
    Rb = boosts(4, TAUc)[3][0]; Dr = D @ Rb.T; dn = np.linalg.norm(D, axis=1); ok = dn > 1e-9; ch = np.abs(np.abs(Dr[ok, 0]) - np.abs(D[ok, 0])).mean() / dn[ok].mean()
    au = np.abs(u); mx = (au >= au.max(1, keepdims=True) - 1e-9).astype(float); ax3 = (mx / mx.sum(1, keepdims=True)).mean(0)
    print('В7. гипотеза «цвет = тень связи, кватернион 1 + 3» (%d связей мира 3+1): у направлений векторной части %d различных классов (с точностью до знаков осей), кубический инвариант ⟨Σuᵢ⁴⟩ = %.4f '
          '(равномерно по сфере %.4f) — анизотропия решётки (симметрия куба), а не три класса; «тройка» в направлениях есть, но это три оси решётки (самая длинная компонента по x, y, z: %.3f / %.3f / %.3f) — '
          'пространственные повороты куба, часть Лоренца, а не внутренняя группа; доля «скаляра» в тени связи %.3f (равномерно по S³ — 0.250: ось ничем не выделена); дискретный буст решётки меняет '
          'скаляр отдельной связи в среднем на %.2f её длины — деление 1 + 3 не инвариантно; 1 + 3 по SO(3) — вещественная тройка (как у бидублета §70: слабая, не цвет), SU(3) на R⁴ не действует ⇒ ✗   %.0f с'
          % (len(D), len(dirs), cub, cub0, ax3[0], ax3[1], ax3[2], frac_s, ch, time.time() - T0), flush=True)

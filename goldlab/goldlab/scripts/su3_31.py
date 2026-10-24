"""Почему SU(3) — из окна? (журнал `track31-doc` §32; гипотеза `slice-doc` §7, `gauge-doc`.)
Гипотеза: калибровочная группа = повороты тени, сохраняющие окно; у золотого кристалла тень 4-мерная (SO(4)), у кубического (θ = 2cos 2π/7) — 8-мерная
(SO(8) ⊃ SU(3)) — «цвет помещается». Проверяем по шагам:
 1. КРИСТАЛЛ. Кубический кристалл 3+1 существует: координаты в Z[θ], форма θt² − x² − y² − z² (лоренцева у нас, определённая у обоих сопряжений), окно —
    шар в 8-мерной тени; плотность = объём шара / 7⁴ (7 = √дискриминанта); бусты с коэффициентами из Z[θ] переводят кристалл в себя точно; время дискретно.
 2. ЧТО В ТЕНИ ВНУТРЕННЕЕ. Буст мира — это поворот тени (форма там определённая). Значит, тень несёт не только «цвет», но и образ группы Лоренца.
    Внутренняя симметрия (действует только на тень, мир не трогает) обязана коммутировать с Лоренцем (Коулмен — Мандула; иначе это не внутренний заряд,
    а индекс, который крутится при бусте, как спин). Считаем: (а) алгебру Ли замыкания образа Лоренца в тени (логарифмы образов бустов + коммутаторы);
    (б) коммутант образа — все повороты тени, коммутирующие с ним. Это и есть максимальная внутренняя группа, которую окно может дать.
 3. ГАЛУА. Гипотеза «три вложения поля → три цвета»: сопряжение переводит мир в тень; проверяем, переводит ли оно порядок в порядок."""
import os, sys, math, time, itertools, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))

class Field:
    """Вполне вещественное поле Q(θ) по минимальному многочлену x^n + c_{n−1}x^{n−1} + … + c₀ (целые). Элементы — целые векторы (a₀ … a_{n−1}) при 1, θ, …"""
    def __init__(self, coeffs, name):
        self.name = name; self.c = np.array(coeffs, dtype=np.int64); self.n = len(coeffs) - 1
        r = np.sort(np.roots(coeffs).real)[::-1]; self.r = r                      # вложения: r[0] > 0 — мир, остальные < 0 — тень
        C = np.zeros((self.n, self.n), dtype=np.int64); C[1:, :-1] = np.eye(self.n - 1, dtype=np.int64); C[:, -1] = -self.c[1:][::-1]   # умножение на θ
        self.C = C; self.V = np.vander(r, self.n, increasing=True)               # значения = V @ a
        self.disc = abs(np.linalg.det(self.V)) ** 2
    def M(self, a):
        """матрица умножения на элемент a (целая)."""
        out = np.zeros((self.n, self.n), dtype=np.int64); P = np.eye(self.n, dtype=np.int64)
        for k in range(self.n): out = out + a[k] * P; P = self.C @ P
        return out
    def mul(self, a, b): return self.M(a) @ np.asarray(b, dtype=np.int64)
    def ev(self, a): return np.asarray(a, float) @ self.V.T                      # (..., n) → значения при всех вложениях
    def elements(self, lo, hi, bounds):
        """все a с lo ≤ a(θ₀) ≤ hi и |a(θ_j)| ≤ bounds[j−1]."""
        box = [(lo, hi)] + [(-b, b) for b in bounds]; Vi = np.linalg.inv(self.V)
        A = np.array(list(itertools.product(*box))) @ Vi.T; l = np.floor(A.min(0)).astype(int); h = np.ceil(A.max(0)).astype(int)
        G = np.array(list(itertools.product(*[range(a, b + 1) for a, b in zip(l, h)])), dtype=np.int64); v = self.ev(G)
        m = (v[:, 0] >= lo) & (v[:, 0] <= hi) & np.all(np.abs(v[:, 1:]) <= np.array(bounds) + 1e-12, axis=1)
        return G[m], v[m]

GOLD = Field([1, -1, -1], 'золотое Q(√5)')                                       # x² − x − 1: τ, τ′
CUBIC = Field([1, 1, -2, -1], 'кубическое Q(2cos 2π/7)')                         # x³ + x² − 2x − 1

def find_boost(F, N=3):
    """p, q ∈ Z[θ] с p² − θq² = 1, p(θ₀) > 1, наименьший p (буст t′ = pt + qx, x′ = θqt + px)."""
    best = None; th = np.zeros(F.n, dtype=np.int64); th[1] = 1
    for q in itertools.product(range(-N, N + 1), repeat=F.n):
        if not any(q): continue
        need = 1 + F.r * F.ev(q) ** 2
        if np.any(need < 0): continue
        for sgn in itertools.product((1, -1), repeat=F.n):
            pv = np.sqrt(need) * np.array(sgn); a = np.linalg.solve(F.V, pv); ai = np.round(a).astype(np.int64)
            if np.abs(a - ai).max() > 1e-8 or pv[0] <= 1: continue
            if np.any(F.mul(ai, ai) - F.mul(th, F.mul(q, q)) != np.eye(1, F.n, 0, dtype=np.int64)[0]): continue
            if best is None or pv[0] < best[2]: best = (ai, np.array(q, dtype=np.int64), pv[0])
    return best

def lorentz_gens(F, dim):
    """образующие собственной группы Лоренца кристалла: бусты вдоль осей (коэффициенты в Z[θ]) и повороты куба (целые) — как 4×4 (или 2×2) матрицы над Z[θ]:
    массив (dim, dim, n) целых коэффициентов."""
    p, q, _ = find_boost(F); th = np.zeros(F.n, dtype=np.int64); th[1] = 1; tq = F.mul(th, q)
    one = np.eye(1, F.n, 0, dtype=np.int64)[0]; gens = []
    for ax in range(1, dim):
        g = np.zeros((dim, dim, F.n), dtype=np.int64)
        for k in range(dim): g[k, k] = one
        g[0, 0] = p; g[ax, ax] = p; g[0, ax] = q; g[ax, 0] = tq; gens.append(g)
    if dim == 4:
        for perm, sg in [((1, 2, 3), (1, 1, 1)), ((2, 3, 1), (1, 1, 1)), ((2, 1, 3), (1, 1, -1)), ((1, 3, 2), (-1, 1, 1))]:   # повороты куба (det = +1)
            g = np.zeros((4, 4, F.n), dtype=np.int64); g[0, 0] = one
            for i, (j, s) in enumerate(zip(perm, sg), 1): g[i, j] = s * one
            if round(np.linalg.det(g[..., 0].astype(float))) == 1: gens.append(g)
    return gens, (p, q)

def image(F, g, j):
    """образ матрицы g (над Z[θ]) при вложении j в масштабированных координатах (√|θ_j|·t, x, …): j = 0 — мир (Лоренц), j ≥ 1 — тень (поворот)."""
    dim = g.shape[0]; G = F.ev(g)[..., j]; D = np.diag([math.sqrt(abs(F.r[j]))] + [1.0] * (dim - 1)); return D @ G @ np.linalg.inv(D)

def shadow_rep(F, g):
    """полный образ в тени: блочно-диагональная матрица по всем сопряжениям (размер dim·(n − 1))."""
    from scipy.linalg import block_diag
    return block_diag(*[image(F, g, j) for j in range(1, F.n)])

def logm_orth(R):
    from scipy.linalg import logm
    L = logm(R).real; return 0.5 * (L - L.T)

def planes(L, tol=1e-9):
    """разложение антисимметричной L = Σ φ_k J_k на повороты в независимых плоскостях (при иррациональных и независимых φ_k/π замыкание exp(tL)
    по целым t — тор, содержащий каждый exp(sJ_k) отдельно)."""
    w, U = np.linalg.eig(L); out = []; used = np.zeros(len(w), bool)
    for i in np.argsort(-w.imag):
        if used[i] or w[i].imag < tol: continue
        u = U[:, i]; a, b = u.real, u.imag; J = np.outer(b, a) - np.outer(a, b); J /= np.abs(np.linalg.eigvals(J)).max()
        out.append(J); used[i] = True
    return out

def lie_closure(mats, tol=1e-8, maxit=6):
    """размерность алгебры Ли, порождённой матрицами (линейная оболочка + коммутаторы до насыщения)."""
    basis = []
    def add(X):
        v = X.ravel();
        if not basis:
            if np.linalg.norm(v) > tol: basis.append(v / np.linalg.norm(v)); return True
            return False
        B = np.array(basis); r = v - B.T @ (B @ v)
        if np.linalg.norm(r) > tol * max(1, np.linalg.norm(v)): basis.append(r / np.linalg.norm(r)); return True
        return False
    for X in mats: add(X)
    n = mats[0].shape[0]
    for _ in range(maxit):
        cur = [b.reshape(n, n) for b in basis]; grew = False
        for A, B in itertools.combinations(cur, 2):
            if add(A @ B - B @ A): grew = True
        if not grew: break
    return len(basis), [b.reshape(n, n) for b in basis]

def commutant(mats, tol=1e-9):
    """(dim коммутанта, dim его антисимметричной части — алгебра внутренних поворотов)."""
    n = mats[0].shape[0]; I = np.eye(n)
    A = np.vstack([np.kron(I, M) - np.kron(M.T, I) for M in mats])                # vec(XM − MX) = 0 (столбцовая векторизация)
    s = np.linalg.svd(A, compute_uv=True); U, S, Vt = s; null = Vt[np.sum(S > tol * S[0]):]
    Xs = [v.reshape(n, n, order='F') for v in null]
    anti = [0.5 * (X - X.T) for X in Xs]; da = lie_closure(anti)[0] if anti and max(np.abs(a).max() for a in anti) > 1e-9 else 0
    return len(Xs), da

def cubic31(rho=2.0, H=3.0):
    """кубический кристалл 3+1 в кубе [−H, H]⁴: события (T, x, y, z), T = √θ·t; тень — 8 чисел. Окно — шар радиуса r: ρ = V₈(r)/7⁴."""
    F = CUBIC; r = (rho * F.disc ** 2 / (math.pi ** 4 / 24)) ** 0.125
    s = [math.sqrt(-v) for v in F.r[1:]]
    Gt, Vt = F.elements(-H / math.sqrt(F.r[0]), H / math.sqrt(F.r[0]), [r / s[0], r / s[1]])
    Gx, Vx = F.elements(-H, H, [r, r])
    axes = [(Gt, np.c_[s[0] * Vt[:, 1], s[1] * Vt[:, 2]], math.sqrt(F.r[0]) * Vt[:, 0]), (Gx, Vx[:, 1:], Vx[:, 0])]
    I = np.zeros((1, 0), dtype=int); W = np.zeros(1)
    for k in range(4):
        Gk, Sk, _ = axes[0 if k == 0 else 1]; w2 = (Sk ** 2).sum(1)
        I = np.c_[np.repeat(I, len(Gk), 0), np.tile(np.arange(len(Gk)), len(I))]; W = np.repeat(W, len(Gk)) + np.tile(w2, len(W))
        keep = W <= r * r; I, W = I[keep], W[keep]
    X = np.c_[axes[0][2][I[:, 0]], axes[1][2][I[:, 1]], axes[1][2][I[:, 2]], axes[1][2][I[:, 3]]]
    Z = np.stack([Gt[I[:, 0]], Gx[I[:, 1]], Gx[I[:, 2]], Gx[I[:, 3]]], 1)        # целые координаты (событие, ось, коэффициент)
    return X, Z, r

if __name__ == '__main__':
    T0 = time.time(); F = CUBIC
    print('поле %s: вложения θ = %s; дискриминант %.4f (√ = %.4f)' % (F.name, ' '.join('%.4f' % v for v in F.r), F.disc, math.sqrt(F.disc)), flush=True)
    # ---- 1. кристалл 3+1 ----
    rho = float(os.environ.get('RHO', '32')); H = float(os.environ.get('H', '5'))
    X, Z, r = cubic31(rho, H)
    print('1. кубический кристалл 3+1 (ρ = %g, окно — 8-мерный шар r = %.4f, куб [−%g, %g]⁴): событий %d   %.0f с' % (rho, r, H, H, len(X), time.time() - T0), flush=True)
    rs = np.random.default_rng(1)
    from goldlab.core import crystal, r_for_density
    Xg = crystal([(-H, H)] * 4, r_for_density(rho, 4)); h = 1.0
    for nm, Y in (('кубический', X), ('золотой (тот же прибор)', Xg)):              # кубы стороной 2 в случайных местах: кристалл «комковат» (слой 0 тяжёлый) — среднее по сдвигам
        cs = rs.uniform(-(H - h), H - h, size=(400, 4)); n_ = np.array([np.all(np.abs(Y - c) <= h, axis=1).sum() for c in cs]); v = rho * (2 * h) ** 4
        print('   плотность, %s: кубы стороной 2 в 400 случайных местах — в среднем %.1f событий, ρV = %.0f (отношение %.4f ± %.4f)' % (nm, n_.mean(), v, n_.mean() / v, n_.std() / v / math.sqrt(len(n_))), flush=True)
    nt = len(np.unique(np.round(X[:, 0], 9))); print('   время дискретно: различных значений t в [−%g, %g] — %d (средний шаг %.4f); слой t = 0 — %d событий' % (H, H, nt, 2 * H / nt, int((np.abs(X[:, 0]) < 1e-12).sum())), flush=True)
    gens, (p, q) = lorentz_gens(F, 4); pv, qv = F.ev(p), F.ev(q)
    eta = math.acosh(pv[0]); angs = [math.degrees(math.acos(v)) for v in pv[1:]]
    print('   буст: p = %s, q = %s (при 1, θ, θ²), p² − θq² = 1 точно; в мире быстрота %.4f (скорость %.4f); в тени — повороты %.2f° и %.2f°' % (p.tolist(), q.tolist(), eta, math.tanh(eta), *angs), flush=True)
    ok = 0; dev = 0.0; form = 0.0; g = gens[0]; Zs = Z[np.random.default_rng(2).choice(len(Z), min(20000, len(Z)), replace=False)]
    for zi in Zs:
        zb = np.array([sum(F.mul(g[a, b], zi[b]) for b in range(4)) for a in range(4)])   # точное действие буста на целые координаты
        v = F.ev(zb); v0 = F.ev(zi)
        sh = lambda v: sum(-F.r[j] * v[0, j] ** 2 + (v[1:, j] ** 2).sum() for j in range(1, F.n))
        dev = max(dev, abs(sh(v) - sh(v0))); ok += sh(v) <= r * r + 1e-9
        form = max(form, abs((F.r[0] * v[0, 0] ** 2 - (v[1:, 0] ** 2).sum()) - (F.r[0] * v0[0, 0] ** 2 - (v0[1:, 0] ** 2).sum())))
    print('   буст на %d случайных событиях: точно в Z[θ]⁴; тень сохраняет длину до %.1e → в окне %d из %d; интервал в мире сохранён до %.1e   %.0f с' % (len(Zs), dev, ok, len(Zs), form, time.time() - T0), flush=True)
    # ---- 2. образ Лоренца в тени и коммутант ----
    print('2. что в тени внутреннее (коммутирует с Лоренцем кристалла):', flush=True)
    for Fd in (GOLD, CUBIC):
        for dim in (2, 4):
            gens, _ = lorentz_gens(Fd, dim); S = [shadow_rep(Fd, g) for g in gens]
            orth = max(np.abs(M @ M.T - np.eye(len(M))).max() for M in S); det = min(np.linalg.det(M) for M in S)
            logs = [J for M in S[:dim - 1] for J in planes(logm_orth(M))]           # бусты: углы иррациональны и независимы → замыкание содержит каждую плоскость
            dl, _ = lie_closure(logs); nsh = dim * (Fd.n - 1)
            dc, da = commutant(S)
            print('   %s, %d+1: тень %d-мерна; образы образующих ортогональны (до %.0e, det ≥ %.3f); замыкание образа Лоренца — алгебра Ли размерности %d из %d (so(%d)); '
                  'коммутант: %d-мерный, внутренних поворотов %d' % (Fd.name, dim - 1, nsh, orth, det, dl, nsh * (nsh - 1) // 2, nsh, dc, da), flush=True)
    from scipy.linalg import block_diag
    gens, _ = lorentz_gens(GOLD, 4); S = [block_diag(image(GOLD, g, 1), image(GOLD, g, 1)) for g in gens]   # две одинаковые копии тени золотого
    dc, da = commutant(S); print('   контроль прибора: тень из двух ОДИНАКОВЫХ копий (буст крутит обе на один угол) — коммутант %d-мерный, внутренних поворотов %d (ждём 1: so(2) смешивает копии)' % (dc, da), flush=True)
    # ---- 3. Галуа ----
    Xw = X[np.random.default_rng(0).choice(len(X), min(400, len(X)), replace=False)]
    idx = np.random.default_rng(0).choice(len(Z), min(400, len(Z)), replace=False); vv = F.ev(Z[idx])   # (событие, ось, вложение)
    for j in range(F.n):
        T = math.sqrt(abs(F.r[j])) * vv[:, 0, j]; Sx = vv[:, 1:, j]; d0 = T[:, None] - T[None]; dr = ((Sx[:, None] - Sx[None]) ** 2).sum(-1)
        frac = ((np.sign(F.r[j]) * d0 ** 2 - dr) > 1e-12)[np.triu_indices(len(T), 1)].mean()
        print('3. вложение %d (θ = %+.4f): доля пар событий, разделённых «времениподобно» в форме θt² − r² — %.3f' % (j, F.r[j], frac), flush=True)
    print('   %.0f с' % (time.time() - T0), flush=True)

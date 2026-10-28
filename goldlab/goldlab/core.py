"""ЯДРО. Весь мир — одна формула и одно отношение; всё остальное в goldlab либо выведено отсюда, либо помечено «взято руками».

    τ = (1 + √5)/2,  τ′ = −1/τ  (сопряжение Галуа: a + bτ ↦ a + bτ′)
    координаты события — числа a + bτ (время ещё × √τ, чтобы форма была τt² − x²);
    «тень» события — те же числа с τ → τ′ (время × √|τ′|).

    СОБЫТИЕ ЕСТЬ  ⟺  ТЕНЬ В ШАРЕ радиуса r          (r задаёт только плотность событий)
    i РАНЬШЕ j    ⟺  j − i во внутреннем световом конусе

Итератора у мира нет: правило задаёт сразу всё пространство-время. Но время у кристалла дискретно (значения t — конечный
набор чисел Z[τ] с тенью в окне), поэтому мир можно честно перечислять слоями: layers()."""
import math
import numpy as np

TAU = (1 + 5 ** .5) / 2          # золотое сечение
TAU_ = -1 / TAU                  # его «тень» τ′
S5 = 5 ** .5
ST, SI = math.sqrt(TAU), math.sqrt(-TAU_)   # масштаб времени в мире и в тени

def numbers(lo, hi, rlo, rhi):
    """все c = a + bτ с lo ≤ c ≤ hi и тенью c′ = a + bτ′ в [rlo, rhi]; возвращает (c, c′)."""
    C, Cp = [], []
    for b in range(math.floor((lo - rhi) / S5) - 1, math.ceil((hi - rlo) / S5) + 2):
        alo = max(math.ceil(lo - b * TAU), math.ceil(rlo - b * TAU_)); ahi = min(math.floor(hi - b * TAU), math.floor(rhi - b * TAU_))
        if ahi < alo: continue
        a = np.arange(alo, ahi + 1, dtype=float); C.append(a + b * TAU); Cp.append(a + b * TAU_)
    if not C: return np.empty(0), np.empty(0)
    return np.concatenate(C), np.concatenate(Cp)

def crystal(box, r, shift=None):
    """ФОРМУЛА МИРА. box = [(t_lo, t_hi), (x_lo, x_hi), ...] — где смотрим (1+1, 2+1, 3+1 — одно и то же правило).
    Возвращает события (t, x, …), у которых |тень − shift|² = (√|τ′|·t′ − s₀)² + (x′ − s₁)² + … ≤ r².
    shift — центр шара тени («сдвиг фазона»: тот же закон, другие события; по умолчанию 0)."""
    (tl, th), *space = box; s = [0.0] * len(box) if shift is None else list(shift)
    c, cp = numbers(tl / ST, th / ST, (s[0] - r) / SI, (s[0] + r) / SI); axes = [(c * ST, (cp * SI - s[0]) ** 2)]
    for k, (lo, hi) in enumerate(space, 1):
        c, cp = numbers(lo, hi, s[k] - r, s[k] + r); axes.append((c, (cp - s[k]) ** 2))
    P = np.zeros((1, len(box))); W = np.zeros(1)
    for k, (c, w2) in enumerate(axes):                       # перебор по осям, сразу выкидывая то, чья тень уже вне шара
        P = np.repeat(P, len(c), 0); W = np.repeat(W, len(c))
        P[:, k] = np.tile(c, len(P) // len(c)); W += np.tile(w2, len(W) // len(c))
        keep = W <= r * r; P, W = P[keep], W[keep]
    return P[np.argsort(P[:, 0], kind='stable')]

def precedes(X):
    """ПОРЯДОК. C[i, j] = True, если i раньше j (j − i во внутреннем конусе)."""
    d = X[None, :, :] - X[:, None, :]
    return (d[..., 0] > 0) & (d[..., 0] ** 2 - (d[..., 1:] ** 2).sum(-1) > 1e-12)

def layers(X, tol=1e-9):
    """ПЕРЕЧИСЛЕНИЕ СЛОЯМИ ВРЕМЕНИ: (t, индексы событий слоя) снизу вверх. Слои — точные значения t кристалла."""
    t = X[:, 0]; o = np.argsort(t, kind='stable'); cut = np.nonzero(np.diff(t[o]) > tol)[0] + 1
    for g in np.split(o, cut): yield float(t[g[0]]), g

# ---------- выведено: окно ↔ плотность (сколько событий на единицу объёма даёт шар радиуса r) ----------
def r_for_density(rho, dim):
    """1+1: ρ = πr²/5; 3+1: ρ = (π²/2)r⁴/25 (объём шара тени / √5^dim)."""
    if dim == 2: return math.sqrt(5 * rho / math.pi)
    if dim == 4: return (25 * rho / (math.pi ** 2 / 2)) ** 0.25
    raise ValueError(dim)

# ---------- выведено: оператор порядка на нитях (track31-doc §192, §270) — одна формула для любого числа осей ----------
# Полный мир 10D — та же формула мира на 10 осях: crystal([t, x, y, z] + [(−r, r)] * 6, r) — тонкие оси — это оси с окном и в мире, и в тени
# (самодуальный куб); у события тонкий мир — все его точки с той же толстой частью. Нить по оси a — точки, у которых равны все прочие координаты.
def gammas(n):
    """эрмитовы Γ₁…Γₙ, {Γᵢ, Γⱼ} = 2δᵢⱼ, размер 2^⌊n/2⌋ (Жордан — Вигнер на ⌊n/2⌋ модах-битах; при нечётном n последняя — киральность)."""
    m = n // 2; P = [np.array(a, complex) for a in ([[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]])]
    def kr(ops):
        out = np.ones((1, 1), complex)
        for o in ops: out = np.kron(out, o)
        return out
    G = [kr([P[2]] * (k // 2) + [P[k % 2]] + [np.eye(2)] * (m - k // 2 - 1)) for k in range(2 * m)]
    if n % 2:
        C = np.eye(2 ** m, dtype=complex)
        for g in G: C = C @ g
        G.append(C * (-1j) ** m)
    return G

def threads(X, a, tol=1e-6):
    """нити оси a: списки индексов точек с равными прочими координатами, по возрастанию координаты a."""
    key = np.round(np.delete(X, a, 1) / tol).astype(np.int64); o = np.lexsort((X[:, a],) + tuple(key[:, ::-1].T))
    cut = np.nonzero(np.any(np.diff(key[o], axis=0) != 0, 1))[0] + 1
    return [g for g in np.split(o, cut) if len(g) > 1]

def order_op(X, axes, mass=None):
    """H = Σ_a Γ_a ⊗ iD_a (D_a — синк по номеру вдоль нити: (−1)^{i−j}/(i − j)) + β·mass (β — ещё одна Γ; mass — число на точку или None).
    Разреженная эрмитова матрица на (точка ⊗ спинор). Нули H — безмассовые семейства; β·mass — поворот цепочки (масса = угол × частота, §260)."""
    import scipy.sparse as sp
    G = gammas(len(axes) + 1); d = G[0].shape[0]; N = len(X); H = sp.csr_matrix((N * d, N * d), dtype=complex)
    for k, a in enumerate(axes):
        r, c, v = [], [], []
        for g in threads(X, a):
            i, j = np.meshgrid(np.arange(len(g)), np.arange(len(g)), indexing='ij'); ok = i != j
            r.append(g[i[ok]]); c.append(g[j[ok]]); v.append((-1.0) ** (i[ok] - j[ok]) / (i[ok] - j[ok]))
        if r: H = H + sp.kron(sp.csr_matrix((1j * np.concatenate(v), (np.concatenate(r), np.concatenate(c))), shape=(N, N)), sp.csr_matrix(G[k]))
    if mass is not None: H = H + sp.kron(sp.diags(np.asarray(mass, float)), sp.csr_matrix(G[-1]))
    return ((H + H.conj().T) / 2).tocsr()

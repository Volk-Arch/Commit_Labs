"""ЯДРО. Весь мир — одна формула и одно отношение; всё остальное в goldlab либо выведено отсюда (world/), либо читает отсюда (instruments/), либо принесено готовым (physics/).

    τ = (1 + √5)/2,  τ′ = −1/τ  (сопряжение Галуа: a + bτ ↦ a + bτ′)
    координаты события — числа a + bτ (время ещё × √τ, чтобы форма была τt² − x²);
    «тень» события — те же числа с τ → τ′ (время × √|τ′|).

    СОБЫТИЕ ЕСТЬ  ⟺  ТЕНЬ В ШАРЕ радиуса r          (r задаёт только плотность событий)
    i РАНЬШЕ j    ⟺  j − i во внутреннем световом конусе

Число осей любое: полный мир — те же две строки на 10 осях, 4 толстые + 6 тонких (тонкая ось — окно и в мире, и в тени: [(−r, r)]).
Итератора у мира нет: правило задаёт сразу всё пространство-время. Но время у кристалла дискретно (значения t — конечный
набор чисел Z[τ] с тенью в окне), поэтому мир можно честно перечислять слоями: layers()."""
import math
import numpy as np

TAU = (1 + 5 ** .5) / 2          # золотое сечение
TAU_ = -1 / TAU                  # его «тень» τ′
RHO_STAR = TAU ** -3             # точная золотая плотность окна ρ* = τ⁻³ = p(1−p) = 0.23606798… (§550, §916)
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

def crystal(box, r, shift=None, shadow=False):
    """ФОРМУЛА МИРА. box = [(t_lo, t_hi), (x_lo, x_hi), ...] — где смотрим (1+1, 2+1, 3+1 — одно и то же правило).
    Возвращает события (t, x, …), у которых |тень − shift|² = (√|τ′|·t′ − s₀)² + (x′ − s₁)² + … ≤ r².
    shift — центр шара тени («сдвиг фазона»: тот же закон, другие события; по умолчанию 0). shadow=True — ещё и тени событий (те же оси, время × √|τ′|)."""
    (tl, th), *space = box; s = [0.0] * len(box) if shift is None else list(shift)
    c, cp = numbers(tl / ST, th / ST, (s[0] - r) / SI, (s[0] + r) / SI); axes = [(c * ST, (cp * SI - s[0]) ** 2, cp * SI)]
    for k, (lo, hi) in enumerate(space, 1):
        c, cp = numbers(lo, hi, s[k] - r, s[k] + r); axes.append((c, (cp - s[k]) ** 2, cp))
    P = np.zeros((1, len(box))); S = np.zeros((1, len(box))); W = np.zeros(1)
    for k, (c, w2, cs) in enumerate(axes):                   # перебор по осям, сразу выкидывая то, чья тень уже вне шара
        P = np.repeat(P, len(c), 0); S = np.repeat(S, len(c), 0); W = np.repeat(W, len(c))
        P[:, k] = np.tile(c, len(P) // len(c)); S[:, k] = np.tile(cs, len(S) // len(c)); W += np.tile(w2, len(W) // len(c))
        keep = W <= r * r; P, S, W = P[keep], S[keep], W[keep]
    o = np.argsort(P[:, 0], kind='stable')
    return (P[o], S[o]) if shadow else P[o]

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
    """Радиус шара тени, дающий ρ событий на единицу dim-объёма: ρ = V_dim·r^dim/√5^dim, V_dim = π^(dim/2)/Γ(dim/2+1).
    Любая размерность: 1+1 (dim=2), 2+1 (3), 3+1 (4), полный мир (10). √5^dim — кообъём решётки Z[τ]^dim.
    Единая формула для всех миров; iterate.r_window и прежние r_dim/r_for_density31 делегируют сюда."""
    V = math.pi ** (dim / 2) / math.gamma(dim / 2 + 1)
    return (rho * 5 ** (dim / 2) / V) ** (1 / dim)

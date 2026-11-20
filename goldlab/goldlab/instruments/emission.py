"""ИЗЛУЧЕНИЕ СЧЁТОМ ПО ПАРАМ — сколько квантов выпускает источник j(x) в 3+1, без конуса и без среза (журнал track31-doc §520).
Число квантов поля массы m₁: N = ∫∫ j*(x)·iΔ(x, y)·j(y), Δ = G_ret − G_adv. Конус кристалл не несёт (§5), но его и не нужно нести: на оболочке
G_{m₁} + Σc_i·G_{m_i} при Σc_i = −1 и всех m_i выше частот источника излучает ровно как G_{m₁} (тяжёлые не излучают, их конусы сокращают конус m₁).
Остаются только хвосты на сравнимых парах — тот же вес, что у пропагатора §495: G_m − G_0 = −m·J₁(mτ)/(4πτ). Условие Σc_i·m_i² = 0 гасит вес при τ → 0,
чтобы пары у самого конуса (где счёт интервала беден) не решали ответ. Выбор тяжёлых масс — не число мира: ответ от него не зависит (проверка — несколько наборов).
Интервал — счётом: событий между N = ρ·πτ⁴/24 ⇒ τ̂ = (24(N + a)/(πρ))^{1/4}, ρ — измеренная густота; a = ½ — канон world.stream.tau_hat."""
import math
import numpy as np
from scipy.special import j1
from goldlab.world.core import precedes
from goldlab.world.stream import tau_hat

def heavy_pair(ma, mb):
    """два тяжёлых с Σc = −1 и Σc·m² = 0: [(m, −c)] — веса разностей (G_{m₁} − G_m)."""
    ca = -mb * mb / (mb * mb - ma * ma); cb = ma * ma / (mb * mb - ma * ma); return [(ma, -ca), (mb, -cb)]

def weight(tau, m1, combo):
    """вес пары: Σ (−c_i)·(G_{m₁} − G_{m_i}) = Σ (−c_i)·[m_iJ₁(m_iτ) − m₁J₁(m₁τ)]/(4πτ)."""
    tau = np.maximum(tau, 1e-9); light = m1 * j1(m1 * tau) / tau if m1 > 0 else 0.0
    return sum(c * (m * j1(m * tau) / tau - light) for m, c in combo) / (4 * math.pi)

def between(XS, X, block=100, zblock=8000):
    """N[x, y] = #{z ∈ X : x ≺ z ≺ y} для x, y из XS (порядок — core)."""
    n = len(XS); Cr = np.zeros((n, len(X)), bool); Cl = np.zeros((n, len(X)), bool)
    for c0 in range(0, n, block):
        d = X[None, :, :] - XS[c0:c0 + block, None, :]; Cr[c0:c0 + block] = (d[..., 0] > 0) & (d[..., 0] ** 2 - (d[..., 1:] ** 2).sum(-1) > 1e-12)
        d = -d; Cl[c0:c0 + block] = (d[..., 0] > 0) & (d[..., 0] ** 2 - (d[..., 1:] ** 2).sum(-1) > 1e-12)
    N = np.zeros((n, n), np.float32)
    for z0 in range(0, len(X), zblock): N += Cr[:, z0:z0 + zblock].astype(np.float32) @ Cl[:, z0:z0 + zblock].astype(np.float32).T
    return N

def quanta(X, rho, jv, S, m1=0.0, combos=((1.5, 3.0),), a=0.5):
    """число квантов: X — события области (вся причинная оболочка опоры), jv — j на событиях, S — номера опоры источника.
    Возвращает {(ma, mb): (N по счёту, N по точному интервалу)} и число пар. Точный интервал — только сверка, в счёт не входит."""
    XS = X[S]; C = precedes(XS); ii, jj = np.nonzero(C); Nm = between(XS, X)
    tau_c = tau_hat(Nm[ii, jj], rho, 4, a)
    dX = XS[jj] - XS[ii]; tau_x = np.sqrt(np.maximum(dX[:, 0] ** 2 - (dX[:, 1:] ** 2).sum(1), 1e-12))
    js = jv[S]; im = np.imag(np.conj(js[jj]) * js[ii]); out = {}
    for ma, mb in combos:
        cb = heavy_pair(ma, mb)
        out[(ma, mb)] = tuple(float(2 * (weight(t, m1, cb) * im).sum() / rho ** 2) for t in (tau_c, tau_x))
    return out, len(ii)

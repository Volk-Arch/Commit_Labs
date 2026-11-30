"""ИЗЛУЧЕНИЕ СЧЁТОМ ПО ПАРАМ — сколько квантов выпускает источник j(x) в 3+1, без конуса и без среза (журнал track31-doc §520).
Число квантов поля массы m₁: N = ∫∫ j*(x)·iΔ(x, y)·j(y), Δ = G_ret − G_adv. Конус кристалл не несёт (§5), но его и не нужно нести: на оболочке
G_{m₁} + Σc_i·G_{m_i} при Σc_i = −1 и всех m_i выше частот источника излучает ровно как G_{m₁} (тяжёлые не излучают, их конусы сокращают конус m₁).
Остаются только хвосты на сравнимых парах — тот же вес, что у пропагатора §495: G_m − G_0 = −m·J₁(mτ)/(4πτ). Условие Σc_i·m_i² = 0 гасит вес при τ → 0,
чтобы пары у самого конуса (где счёт интервала беден) не решали ответ. Выбор тяжёлых масс — не число мира: ответ от него не зависит (проверка — несколько наборов).
Интервал — счётом: событий между N = ρ·πτ⁴/24 ⇒ τ̂ = (24(N + a)/(πρ))^{1/4}, ρ — измеренная густота; a = ½ — канон world.stream.tau_hat."""
import math
import numpy as np
from scipy.special import j1
from goldlab.world.order import causal, rel_two
from goldlab.world.stream import tau_hat

def heavy_pair(ma, mb):
    """два тяжёлых с Σc = −1 и Σc·m² = 0: [(m, −c)] — веса разностей (G_{m₁} − G_m)."""
    ca = -mb * mb / (mb * mb - ma * ma); cb = ma * ma / (mb * mb - ma * ma); return [(ma, -ca), (mb, -cb)]

def weight(tau, m1, combo):
    """вес пары: Σ (−c_i)·(G_{m₁} − G_{m_i}) = Σ (−c_i)·[m_iJ₁(m_iτ) − m₁J₁(m₁τ)]/(4πτ)."""
    tau = np.maximum(tau, 1e-9); light = m1 * j1(m1 * tau) / tau if m1 > 0 else 0.0
    return sum(c * (m * j1(m * tau) / tau - light) for m, c in combo) / (4 * math.pi)

def between(XS, X, zblock=8000):
    """N[x, y] = #{z ∈ X : x ≺ z ≺ y} для x, y из XS (порядок — единый читатель order.rel_two)."""
    n = len(XS); Cr = rel_two(XS, X); Cl = rel_two(X, XS).T
    N = np.zeros((n, n), np.float32)
    for z0 in range(0, len(X), zblock): N += Cr[:, z0:z0 + zblock].astype(np.float32) @ Cl[:, z0:z0 + zblock].astype(np.float32).T
    return N

def quanta(X, rho, jv, S, m1=0.0, combos=((1.5, 3.0),), a=0.5):
    """число квантов: X — события области (вся причинная оболочка опоры), jv — j на событиях, S — номера опоры источника.
    Возвращает {(ma, mb): (N по счёту, N по точному интервалу)} и число пар. Точный интервал — только сверка, в счёт не входит."""
    XS = X[S]; C = causal(XS); ii, jj = np.nonzero(C); Nm = between(XS, X)
    tau_c = tau_hat(Nm[ii, jj], rho, 4, a)
    dX = XS[jj] - XS[ii]; tau_x = np.sqrt(np.maximum(dX[:, 0] ** 2 - (dX[:, 1:] ** 2).sum(1), 1e-12))
    js = jv[S]; im = np.imag(np.conj(js[jj]) * js[ii]); out = {}
    for ma, mb in combos:
        cb = heavy_pair(ma, mb)
        out[(ma, mb)] = tuple(float(2 * (weight(t, m1, cb) * im).sum() / rho ** 2) for t in (tau_c, tau_x))
    return out, len(ii)


def pv_weight(tau, M, heavies):
    """Массово-согласованная Паули–Вилларс регуляризация (D1 §900):
    решает Σ c_i = −1 и Σ c_i·m_i^{2k} = −M^{2k} (k=1..p−1), чтобы вес при τ→0 обращался в O(τ^{2p−2})
    для ЛЮБОЙ массы M (исправляет ненулевой остаток −M²/2 на конусе от прежней heavy_pair при M>0).
    При p=3 (три тяжёлые массы выше ω источника) вес = O(τ⁴) на конусе → шумовой пол §591 падает на порядки."""
    tau = np.maximum(tau, 1e-9)
    ms = np.asarray(heavies, float); p = len(ms)
    A = np.array([ms ** (2 * k) for k in range(p)])
    rhs = np.array([-M ** (2 * k) for k in range(p)])
    c = np.linalg.solve(A, rhs)
    out = -M * j1(M * tau) / tau if M > 0 else np.zeros_like(tau)
    for ci, mi in zip(c, ms):
        out -= ci * mi * j1(mi * tau) / tau
    return out / (4 * math.pi)


def pair_spectrum_pv(X_s, rho_s, jv, Ms, combos=((1.4, 2.0, 2.8), (1.6, 2.3, 3.2)), blk=512, backend=None):
    """Быстрый GPU/CPU расчёт спектра N₁(M) для всех масс M за ОДИН проход по причинным парам (D1 §900):
    гистограмма Im(j*(y)j(x)) по бинам τ² = Δt²−Δr² + свёртка с матрицей PV-весов W[M, τ²].
    Позволяет обрабатывать 10⁸–10⁹ причинных пар за секунды (резкий порог 2m = ω)."""
    from goldlab.world.compute import resolve_backend
    nS = len(X_s)
    tmax = float(X_s[:, 0].max() - X_s[:, 0].min())
    nbins = 200001; umax = tmax * tmax + 1.0; du = umax / (nbins - 1)
    tau_tab = np.sqrt(np.arange(nbins) * du) + 1e-9
    W_tab = np.zeros((len(Ms), nbins), np.float64)
    for iM, M in enumerate(Ms):
        W_tab[iM] = np.mean([pv_weight(tau_tab, float(M), h) for h in combos], axis=0)
    use_gpu = resolve_backend(backend, fast='gpu') == 'gpu'
    npairs = 0
    if use_gpu:
        import cupy as cp
        Xsg = cp.asarray(X_s, cp.float32); jvg = cp.asarray(jv, cp.complex64)
        hist_g = cp.zeros(nbins, cp.float64)
        for a in range(0, nS, blk):
            b = min(nS, a + blk)
            dt = Xsg[a:b, 0:1] - Xsg[None, :, 0]
            dx2 = ((Xsg[a:b, 1:][:, None, :] - Xsg[None, :, 1:]) ** 2).sum(2)
            u = dt * dt - dx2; ok = (dt > 1e-6) & (u > 1e-10)
            if not ok.any(): continue
            im = cp.imag(cp.conj(jvg[a:b, None]) * jvg[None, :])
            ii_ok, jj_ok = cp.nonzero(ok)
            idx = cp.clip(cp.rint(u[ii_ok, jj_ok] / du).astype(cp.int32), 0, nbins - 1)
            cp.add.at(hist_g, idx, im[ii_ok, jj_ok].astype(cp.float64))
            npairs += int(len(ii_ok))
        cp.cuda.Stream.null.synchronize()
        hist = cp.asnumpy(hist_g)
    else:
        hist = np.zeros(nbins, np.float64)
        for a in range(0, nS, blk):
            b = min(nS, a + blk)
            dt = X_s[a:b, 0:1] - X_s[None, :, 0]
            dx2 = ((X_s[a:b, 1:][:, None, :] - X_s[None, :, 1:]) ** 2).sum(2)
            u = dt * dt - dx2; ok = (dt > 1e-6) & (u > 1e-10)
            if not ok.any(): continue
            im = np.imag(np.conj(jv[a:b, None]) * jv[None, :])
            ii_ok, jj_ok = np.nonzero(ok)
            idx = np.clip(np.rint(u[ii_ok, jj_ok] / du).astype(np.int32), 0, nbins - 1)
            np.add.at(hist, idx, im[ii_ok, jj_ok])
            npairs += int(len(ii_ok))
    return (2.0 / (rho_s * rho_s)) * (W_tab @ hist), npairs


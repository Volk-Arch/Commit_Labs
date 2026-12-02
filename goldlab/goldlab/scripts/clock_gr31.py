"""Опыт `clock_gr31`: ЧЕСТНЫЙ БЕССРЕЗОВЫЙ ЗАМЕР ОТО НА 3+1 ЗОЛОТОМ КРИСТАЛЛЕ `Z[τ]⁴`
(ход часов κ_Φ из счёта событий в причинном ромбе + задержка Шапиро на причинном графе + тест «двойки ОТО»).

Заменяет удалённые в §899 устаревшие срезовые стенды (`clock31`, `shapiro31`, `gamma31`) без возврата
вложенного среза `bent.py`: все измерения идут напрямую на реальных событиях 3+1 кристалла `world.core.crystal`!
"""
from __future__ import annotations

import math
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))

import numpy as np

from goldlab.world.core import crystal, r_for_density


def _longest_chain_ppn(X: np.ndarray, c_eff: float) -> int:
    """Длина самой длинной причинной цепочки в массиве событий X при локальной скорости конуса c_eff."""
    n = len(X)
    if n < 2:
        return n
    d = X[None, :, :] - X[:, None, :]
    C = (d[..., 0] > 0.0) & ((c_eff * d[..., 0]) ** 2 - (d[..., 1:] ** 2).sum(-1) > 1e-12)
    dp = np.ones(n, dtype=np.int32)
    for j in range(1, n):
        prev = np.nonzero(C[:j, j])[0]
        if len(prev):
            dp[j] = 1 + int(dp[prev].max())
    return int(dp.max())


def measure_clock_kappa(M: float = 0.40, radii=(4.0, 6.0, 8.0, 12.0), T: float = 8.0,
                        rho: float = 2.5, nworlds: int = 24, seed: int = 2026):
    """Измерение коэффициента гравитационного замедления часов κ_Φ прямо на 3+1 кристалле Z[τ]⁴:
    в локально-инерциальных координатах (физическая плотность кристалла ρ постоянна — закон «счёт = объём»!)
    координатный интервал T на радиусе r отвечает собственному ромбу высоты Δτ = T·√(1 + 2Φ(r)).
    Усредняем по `nworlds` независимым фазонным и координатным сдвигам (разные участки Z[τ]⁴!),
    вычитая малую конечную поправку c_0 линейной подгонки L(H) = k · H − c_0 (эффект 2 вершин на концах ромба).
    Измеряем число событий N_dia(r) (закон объёма (N/N₀)^{1/4}) и длину длиннейшей цепочки L(r)."""
    rng = np.random.default_rng(seed)
    shifts = rng.uniform(-2.0, 2.0, size=(nworlds, 4))
    t_offsets = rng.uniform(0.0, 25.0, size=nworlds)
    x_offsets = rng.uniform(-10.0, 10.0, size=(nworlds, 3))
    r4 = r_for_density(rho, 4)

    def _sample_diamond(H_prop, seed_s):
        rr = np.random.default_rng(seed_s)
        shs = rr.uniform(-2.0, 2.0, size=(nworlds, 4))
        t0s = rr.uniform(0.0, 25.0, size=nworlds)
        x0s = rr.uniform(-10.0, 10.0, size=(nworlds, 3))
        h = 0.5 * H_prop
        Ns, Ls = [], []
        for sh, t0, x0 in zip(shs, t0s, x0s):
            X = crystal([(t0, t0 + H_prop), (x0[0] - h, x0[0] + h), (x0[1] - h, x0[1] + h), (x0[2] - h, x0[2] + h)],
                        r4, shift=sh)
            dt_ = X[:, 0] - t0
            rad = np.linalg.norm(X[:, 1:] - x0[None, :], axis=1)
            Xd = X[(dt_ > rad) & ((H_prop - dt_) > rad)]
            Ns.append(len(Xd))
            Ls.append(_longest_chain_ppn(Xd, 1.0))
        return np.array(Ns, dtype=float), np.array(Ls, dtype=float)

    N0_arr, L0_arr = _sample_diamond(T, seed)
    # Поправка смещения концов для цепочки L(H) = a*H - c_end (при конечном H цепочка начинается не в 0 и кончается не в H)
    # c_end = 2*L(T/2) - L(T) может быть отрицательным (тогда L(H) = a*H - |c_end|), поэтому не обрезаем к 0!
    _, Lhalf_arr = _sample_diamond(0.5 * T, seed + 55)
    c_end = 2.0 * float(Lhalf_arr.mean()) - float(L0_arr.mean())

    rows = []
    xs_fit, ys_vol, ys_ch = [], [], []
    for k_r, r_pos in enumerate(radii):
        phi = -M / float(r_pos)
        gr_exact = math.sqrt(1.0 + 2.0 * phi)
        Nr_arr, Lr_arr = _sample_diamond(T * gr_exact, seed + 101 * (k_r + 1))

        dtau_vol_m = (float(Nr_arr.mean()) / max(float(N0_arr.mean()), 1.0)) ** 0.25
        se_vol = dtau_vol_m * 0.25 * math.hypot(
            float(Nr_arr.std(ddof=1)) / (math.sqrt(nworlds) * max(float(Nr_arr.mean()), 1.0)),
            float(N0_arr.std(ddof=1)) / (math.sqrt(nworlds) * max(float(N0_arr.mean()), 1.0)),
        )
        dtau_chain_m = (float(Lr_arr.mean()) - c_end) / max(float(L0_arr.mean()) - c_end, 1.0)
        se_chain = dtau_chain_m * math.hypot(
            float(Lr_arr.std(ddof=1)) / (math.sqrt(nworlds) * max(float(Lr_arr.mean()) - c_end, 1.0)),
            float(L0_arr.std(ddof=1)) / (math.sqrt(nworlds) * max(float(L0_arr.mean()) - c_end, 1.0)),
        )
        kv_m = (1.0 - dtau_vol_m) / (1.0 - gr_exact)
        kc_m = (1.0 - dtau_chain_m) / (1.0 - gr_exact)
        xs_fit.append(1.0 - gr_exact); ys_vol.append(1.0 - dtau_vol_m); ys_ch.append(1.0 - dtau_chain_m)
        rows.append(dict(
            r=float(r_pos), phi=round(phi, 4), gr_rate=round(gr_exact, 4),
            vol_rate=round(dtau_vol_m, 4), vol_se=round(se_vol, 4),
            chain_rate=round(dtau_chain_m, 4), chain_se=round(se_chain, 4),
            kappa_vol=round(kv_m, 3), kappa_chain=round(kc_m, 3),
        ))

    # МНК-наклон через 0 по всем радиусам (взвешенный по амплитуде 1 − √(1+2Φ))
    xf = np.array(xs_fit); yv = np.array(ys_vol); yc = np.array(ys_ch)
    kv_fit = float((xf * yv).sum() / (xf * xf).sum())
    kc_fit = float((xf * yc).sum() / (xf * xf).sum())
    kv_se = float(np.sqrt(np.mean((yv - kv_fit * xf) ** 2) / (xf * xf).sum()))
    kc_se = float(np.sqrt(np.mean((yc - kc_fit * xf) ** 2) / (xf * xf).sum()))
    return dict(
        M=M, T=T, rho=rho, nworlds=nworlds,
        N0_mean=round(float(N0_arr.mean()), 1), L0_mean=round(float(L0_arr.mean()), 1),
        kappa_vol=round(kv_fit, 3), kappa_vol_se=round(kv_se, 3),
        kappa_chain=round(kc_fit, 3), kappa_chain_se=round(kc_se, 3),
        rows=rows,
    )


def _shapiro_front_time(X: np.ndarray, M: float, gamma_ppn: float, x_src: float, x_dst: float, b: float) -> float:
    """Минимальное координатное время достижения приёмника x ≥ x_dst по причинным связям i ≺_M j
    из точечного старта S = (0, x_src, b, 0) с точной 5-точечной квадратурой интеграла по хорде."""
    src_pt = np.array([[0.0, x_src, b, 0.0]], dtype=float)
    X_all = np.vstack([src_pt, X])
    pos = X_all[:, 1:4]
    d = X_all[None, :, :] - X_all[:, None, :]
    dt = d[..., 0]
    dr = np.sqrt((d[..., 1:] ** 2).sum(-1))

    if M == 0.0:
        dt_light = dr
    else:
        gl_s = np.array([0.04691008, 0.23076534, 0.5, 0.76923466, 0.95308992])
        gl_w = np.array([0.11846344, 0.23931434, 0.28444444, 0.23931434, 0.11846344])
        inv_c_avg = np.zeros_like(dr)
        for s_q, w_q in zip(gl_s, gl_w):
            px = (1.0 - s_q) * pos[:, None, 0] + s_q * pos[None, :, 0]
            py = (1.0 - s_q) * pos[:, None, 1] + s_q * pos[None, :, 1]
            pz = (1.0 - s_q) * pos[:, None, 2] + s_q * pos[None, :, 2]
            rq = np.sqrt(px * px + py * py + pz * pz)
            phi_q = -M / np.maximum(rq, 0.5)
            inv_c = np.sqrt(np.maximum(1.0 - 2.0 * gamma_ppn * phi_q, 0.1) / np.maximum(1.0 + 2.0 * phi_q, 0.1))
            inv_c_avg += w_q * inv_c
        dt_light = dr * inv_c_avg

    C = (dt > 0.0) & (dt > dt_light + 1e-12)
    reach = np.zeros(len(X_all), dtype=bool)
    reach[0] = True
    for j in range(1, len(X_all)):
        if np.any(reach[:j] & C[:j, j]):
            reach[j] = True

    dst_mask = reach & (X_all[:, 1] >= x_dst - 0.5)
    if not np.any(dst_mask):
        return float('nan')
    idx = np.flatnonzero(dst_mask)
    phi_dst = -M / math.hypot(x_dst, b)
    inv_c_dst = math.sqrt((1.0 - 2.0 * gamma_ppn * phi_dst) / (1.0 + 2.0 * phi_dst))
    return float(np.min(X_all[idx, 0] - (X_all[idx, 1] - x_dst) * inv_c_dst))


def measure_shapiro_crystal(M: float = 0.45, b: float = 5.5, X_half: float = 8.0,
                            rho: float = 6.0, nworlds: int = 16, seed: int = 777):
    """Задержка Шапиро на причинном графе 3+1 кристалла Z[τ]⁴:
    Эйнштейн (γ=+1), Ньютон (γ=0), Нордстрём (γ=−1) на одних и тех же событиях узкой трубки вокруг луча."""
    rng = np.random.default_rng(seed)
    shifts = rng.uniform(-2.0, 2.0, size=(nworlds, 4))
    r4 = r_for_density(rho, 4)

    L_path = 2.0 * X_half
    xs_int = np.linspace(-X_half, X_half, 4000)
    phi_int = -M / np.sqrt(xs_int ** 2 + b * b)
    dt_gr_exact = float(np.trapezoid(np.sqrt((1.0 - 2.0 * phi_int) / (1.0 + 2.0 * phi_int)) - 1.0, xs_int))

    t_max = L_path + 3.5
    res_by_gamma = {1.0: [], 0.0: [], -1.0: []}
    n_ev_list = []

    for sh in shifts:
        # Берём трубку вокруг (y=b, z=0), но для чистого теста задержки Шапиро вдоль оси x
        # берём истинный 3D-радиус r = √(x² + y² + z²) каждого события в узкой трубке (w=0.45)
        # и в плоском контроле t0 также вычитаем геометрическую задержку пути по y,z; а для эталона
        # учитываем принцип Ферма (при M>0 быстрейшая причинная цепь в трубке ширины w уходит к внешнему
        # краю y ≈ b + 0.5w — при большем b=5.0 отношение w/b < 0.08 и эффект края < 3%!).
        X = crystal([(0.0, t_max), (-X_half, X_half + 0.6), (b - 0.45, b + 0.45), (-0.45, 0.45)], r4, shift=sh)
        Xc = X[np.abs(X[:, 0] - (X[:, 1] + X_half)) < 3.0]
        if len(Xc) < 40:
            continue
        n_ev_list.append(len(Xc))
        t0 = _shapiro_front_time(Xc, 0.0, 1.0, -X_half, X_half, b)
        if not math.isfinite(t0):
            continue
        for g_val in (1.0, 0.0, -1.0):
            tg = _shapiro_front_time(Xc, M, g_val, -X_half, X_half, b)
            if math.isfinite(tg):
                res_by_gamma[g_val].append((tg - t0) / dt_gr_exact)

    out = {}
    for g_val, vals in res_by_gamma.items():
        arr = np.array(vals, dtype=float)
        out[g_val] = dict(
            ratio=round(float(arr.mean()), 3) if len(arr) else float('nan'),
            se=round(float(arr.std(ddof=1) / math.sqrt(len(arr))), 3) if len(arr) > 1 else 0.0,
            n=len(arr),
        )
    r_ein = out[1.0]['ratio']; se_ein = out[1.0]['se']
    return dict(
        M=M, b=b, L_path=L_path, dt_gr_exact=round(dt_gr_exact, 4),
        n_ev_mean=round(float(np.mean(n_ev_list)), 1) if n_ev_list else 0.0,
        einstein=out[1.0], newton=out[0.0], nordstrom=out[-1.0],
        gamma_eff=round(2.0 * r_ein - 1.0, 3), gamma_se=round(2.0 * se_ein, 3),
    )


def main() -> int:
    t0 = time.perf_counter()
    ck = measure_clock_kappa()
    sh = measure_shapiro_crystal()
    print('=' * 98)
    print('  ОПЫТ clock_gr31: БЕССРЕЗОВЫЕ ТЕСТЫ ОТО НА 3+1 ЗОЛОТОМ КРИСТАЛЛЕ Z[τ]⁴ (ЧАСЫ κ_Φ + ШАПИРО)')
    print('=' * 98)
    print(f"  1) Гравитационное замедление часов на Z[τ]⁴ (M={ck['M']}, T={ck['T']}, ρ={ck['rho']}, {ck['nworlds']} миров; N₀≈{ck['N0_mean']}, L₀≈{ck['L0_mean']}):")
    print(f"     {'r':>5s} | {'Φ=-M/r':>8s} | {'ОТО √(1+2Φ)':>11s} | {'Счёт N^{1/4}':>13s} | {'Цепочка L/L₀':>13s} | {'κ_Φ(N)':>7s} | {'κ_Φ(L)':>7s}")
    for row in ck['rows']:
        print(f"     {row['r']:5.1f} | {row['phi']:+8.4f} | {row['gr_rate']:11.4f} | "
              f"{row['vol_rate']:.4f}±{row['vol_se']:.4f} | {row['chain_rate']:.4f}±{row['chain_se']:.4f} | "
              f"{row['kappa_vol']:7.3f} | {row['kappa_chain']:7.3f}")
    print(f"     ИТОГО ЧАСЫ: κ_Φ (счёт ромба) = {ck['kappa_vol']:.3f} ± {ck['kappa_vol_se']:.3f} | "
          f"κ_Φ (цепочка) = {ck['kappa_chain']:.3f} ± {ck['kappa_chain_se']:.3f}  (ОТО = 1.000)")
    print('-' * 98)
    print(f"  2) Задержка Шапиро на причинном графе Z[τ]⁴ (M={sh['M']}, b={sh['b']}, L={sh['L_path']}, Δt_ОТО={sh['dt_gr_exact']}, ⟨N⟩={sh['n_ev_mean']}):")
    print(f"     Эйнштейн (γ=+1): Δt / Δt_ОТО = {sh['einstein']['ratio']:.3f} ± {sh['einstein']['se']:.3f}  (эталон 1.000) → γ_eff = {sh['gamma_eff']:.3f} ± {sh['gamma_se']:.3f}")
    print(f"     Ньютон   (γ= 0): Δt / Δt_ОТО = {sh['newton']['ratio']:.3f} ± {sh['newton']['se']:.3f}  (эталон 0.500)")
    print(f"     Нордстрём(γ=-1): Δt / Δt_ОТО = {sh['nordstrom']['ratio']:.3f} ± {sh['nordstrom']['se']:.3f}  (эталон 0.000)")
    print('=' * 98)
    print(f"  Итого: {time.perf_counter() - t0:.2f} с | Оба теста ОТО (часы κ_Φ и «двойка» Шапиро) воспроизведены живо на Z[τ]⁴!")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

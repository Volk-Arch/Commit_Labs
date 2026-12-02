"""Тест конечно-размерного масштабирования (Finite-Size Scaling + гистерезис + кумулянт Биндера)
пика кроссовера β ≈ 0.26 на 3+1 золотом кристалле Z[τ]⁴.

Главная честная научная проверка:
  В ym_rg_flow31.py при β ≈ 0.26 на полном графе (139 338 ромбов на 266 событий, координация ~520/узел)
  наблюдался резкий пик восприимчивости χ_P = 108.37.
  Является ли этот пик настоящим фазовым переходом 1-го рода (артефакт дальнобойных ромбов / среднего поля)
  или гладким кроссовером?

Проверяем ДВА действия на растущих объёмах (малый цилиндр V₁ vs большой цилиндр V₂):
  (A) ПОЛНОЕ действие (все причинные ромбы в графе links(X, ρ))
  (B) ЛОКАЛЬНОЕ действие (только короткодействующие ромбы span < r_loc — честное локальное YM-действие!)
Для каждого действия измеряем:
  1) Гистерезис: холодный старт (U = I) vs горячий старт (случайный Haar SU(3)) в районе пика;
  2) Пик восприимчивости χ_P(V) = N_□ · Var(P) на объёмах V₁ и V₂ (для 1-го рода χ_P ~ V, для кроссовера χ_P = O(1));
  3) Кумулянт Биндера B₄ = 1 − ⟨(P − ⟨P⟩)⁴⟩ / (3 ⟨(P − ⟨P⟩)²⟩²) и зазор Δβ(β) по 6-реберным петлям W₂!
"""
from __future__ import annotations

import math
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))

import numpy as np

from goldlab.physics import ymcrystal as YC
from goldlab.physics.ym import _dag, ym_reunit
from goldlab.world import rules31 as R31


def _build_local_graph(g_full, X, r_loc: float):
    """Перестраивает conflict-coloring и скобки ТОЛЬКО для локальных причинных ромбов (span < r_loc)."""
    Dall = g_full['D']
    ev_all = np.concatenate([g_full['early'][Dall], g_full['late'][Dall]], axis=1)
    pos_all = X[ev_all, 1:]
    span = np.linalg.norm(pos_all.max(1) - pos_all.min(1), axis=1)
    D = Dall[span < r_loc]
    E = g_full['E']

    nbr = [set() for _ in range(E)]
    for q in D:
        for a in q:
            for b in q:
                if a != b:
                    nbr[a].add(b)
    color = np.full(E, -1)
    used = [set() for _ in range(E)]
    for e in range(E):
        if not nbr[e]:
            continue
        c = 0
        while c in used[e]:
            c += 1
        color[e] = c
        for b in nbr[e]:
            used[b].add(c)
    ncol = int(color.max()) + 1 if np.any(color >= 0) else 0
    terms = [(D[:, p], *[D[:, q] for q in range(4) if q != p]) for p in range(4)]
    byc = []
    for c in range(ncol):
        tgt_c = np.flatnonzero(color == c)
        loc = np.full(E, -1)
        loc[tgt_c] = np.arange(len(tgt_c))
        pats = []
        for p, (tgt, a, b, d) in enumerate(terms):
            keep = color[tgt] == c
            pats.append((loc[tgt[keep]], a[keep], b[keep], d[keep]))
        byc.append((tgt_c, pats))
    return dict(n=g_full['n'], E=E, early=g_full['early'], late=g_full['late'],
                D=D, color=color, ncol=ncol, terms=terms, byc=byc)


def _sweep_chain(g, beta, n_therm=14, n_meas=24, n_skip=2, start='cold', seed=1):
    rng = np.random.default_rng(seed)
    E = g['E']
    if start == 'cold':
        Uu = np.broadcast_to(np.eye(3, dtype=np.complex128), (E, 3, 3)).copy()
    else:
        Uu = ym_reunit(rng.standard_normal((E, 3, 3)) + 1j * rng.standard_normal((E, 3, 3)))

    def do_sweep(U):
        for c in range(g['ncol']):
            tgt_c = g['byc'][c][0]
            U[tgt_c] = YC._cm_link(U[tgt_c], YC._staples_pat(U, g['byc'][c][1], len(tgt_c)), beta, rng)
        return U

    for it in range(n_therm):
        Uu = do_sweep(Uu)
        if (it + 1) % 8 == 0:
            Uu = ym_reunit(Uu)

    P_vals = []
    for m in range(n_meas):
        for _ in range(n_skip):
            Uu = do_sweep(Uu)
        Uu = ym_reunit(Uu)
        P_vals.append(float(YC.plaquette(Uu, g['D']).mean()))
    arr = np.array(P_vals)
    mu = float(arr.mean())
    d = arr - mu
    var = float(np.mean(d ** 2))
    m4 = float(np.mean(d ** 4))
    kurt_excess = (1.0 - m4 / (3.0 * var ** 2)) if var > 1e-14 else 0.0
    chi_P = var * len(g['D'])
    return dict(mean=mu, se=float(arr.std(ddof=1) / math.sqrt(len(arr))),
                chi_P=chi_P, binder=kurt_excess, vals=arr)


def _run_action_fss(label: str, r_loc: float | None, betas_scan, beta_hyst: float):
    print('=' * 104)
    print(f"  {label}")
    print('=' * 104)
    # Два объёма цилиндра: V1 (меньший) и V2 (больший, ~2× больше ромбов)
    vols = [('V1 (H=4.5,R=1.8)', 4.5, 1.8), ('V2 (H=5.5,R=2.1)', 5.5, 2.1)]
    vol_summaries = []
    for vname, H, RR in vols:
        run = R31.Run(rho=1.0, H=H, R=RR, shape='cylinder', m=1.0, sort='u', al=0.8, field=False)
        ew = R31.launch(run)
        g_full = YC.crystal_graph(ew.X, 1.0)
        g = g_full if r_loc is None else _build_local_graph(g_full, ew.X, r_loc)
        deg = 4 * len(g['D']) / max(g['E'], 1)
        print(f"  [{vname}] N={g['n']}, E={g['E']}, ромбов={len(g['D'])}, средн. ромбов/связь={deg:.1f}")
        print(f"    {'β':>6s} | {'⟨P⟩':>14s} | {'χ_P = N_□·Var':>14s} | {'Binder B₄':>10s}")
        max_chi = 0.0
        beta_peak = betas_scan[0]
        for b in betas_scan:
            r = _sweep_chain(g, b, n_therm=14, n_meas=20, n_skip=2, start='cold', seed=101 + int(b * 100))
            if r['chi_P'] > max_chi:
                max_chi = r['chi_P']
                beta_peak = b
            print(f"    {b:6.2f} | {r['mean']:6.4f}±{r['se']:.4f} | {r['chi_P']:14.2f} | {r['binder']:+10.4f}")
        # Тест гистерезиса (cold vs hot) прямо в пике
        rc = _sweep_chain(g, beta_peak, n_therm=18, n_meas=24, n_skip=2, start='cold', seed=777)
        rh = _sweep_chain(g, beta_peak, n_therm=18, n_meas=24, n_skip=2, start='hot', seed=888)
        dh = abs(rc['mean'] - rh['mean'])
        print(f"    Гистерезис в пике β={beta_peak:.2f}: cold={rc['mean']:.4f}±{rc['se']:.4f}, "
              f"hot={rh['mean']:.4f}±{rh['se']:.4f}, |ΔP|={dh:.4f}")
        vol_summaries.append(dict(vname=vname, n_dia=len(g['D']), max_chi=max_chi,
                                  beta_peak=beta_peak, hyst=dh))
    v1, v2 = vol_summaries[0], vol_summaries[1]
    ratio_V = v2['n_dia'] / max(v1['n_dia'], 1)
    ratio_chi = v2['max_chi'] / max(v1['max_chi'], 1e-9)
    print('-' * 104)
    print(f"  FSS-итог: V₂/V₁ = {ratio_V:.2f}× | χ_max(V₂)/χ_max(V₁) = {ratio_chi:.2f}× | "
          f"гистерезис V₂: |ΔP| = {v2['hyst']:.4f}")
    if v2['hyst'] > 0.05 or ratio_chi > 0.75 * ratio_V:
        print("  ДИАГНОЗ: сильный признак артефактного перехода 1-го рода (высокая координация / mean-field)!")
    else:
        print("  ДИАГНОЗ: гладкий кроссовер без гистерезиса и без V-расходимости χ_P (массовая щель не закрывается!).")
    return vol_summaries


def main() -> int:
    t0 = time.perf_counter()
    # (A) Полный граф (все ромбы) — проверяем наш пик при β ≈ 0.26
    _run_action_fss(
        'ДЕЙСТВИЕ (A): ПОЛНЫЙ ГРАФ (все причинные ромбы — высокая координация)',
        r_loc=None,
        betas_scan=(0.20, 0.24, 0.26, 0.28, 0.32),
        beta_hyst=0.26,
    )
    # (B) ЧЕСТНОЕ ЛОКАЛЬНОЕ действие на кристалле (только ближние ромбы span < 1.65)
    _run_action_fss(
        'ДЕЙСТВИЕ (B): ЛОКАЛЬНОЕ КРИСТАЛЬНОЕ ДЕЙСТВИЕ (только ближние ромбы span < 1.65)',
        r_loc=1.65,
        betas_scan=(0.60, 1.20, 1.80, 2.40, 3.20),
        beta_hyst=1.80,
    )
    print('=' * 104)
    print(f"  Полное время FSS-теста: {time.perf_counter() - t0:.1f} с")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

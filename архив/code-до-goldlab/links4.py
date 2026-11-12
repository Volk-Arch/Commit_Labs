#!/usr/bin/env python3
"""СВЯЗИ ЗОЛОТОГО КРИСТАЛЛА 3+1: быстрый счёт и статистика (собственное время связей, число на событие).
Связь i → j: i ≺ j и между ними нет событий. Для золота проверяем, ограничено ли τ связи (нет больших пустот) —
тогда кандидатов можно отбирать по τ < τ_cut, и счёт становится дешёвым."""
import sys, math, time, numpy as np
sys.argv = sys.argv[:1]
from gold4 import points_in_box, r_for_density
def world(rho, T, S):
    return points_in_box([(-T, T), (-S, S), (-S, S), (-S, S)], r_for_density(rho))
def links_of(P, j, tau_cut=None):
    d = P[j] - P; tau2 = d[:, 0] ** 2 - (d[:, 1:] ** 2).sum(1)
    past = (d[:, 0] > 0) & (tau2 > 1e-12); Pi = np.nonzero(past)[0]
    cand = Pi if tau_cut is None else Pi[tau2[Pi] < tau_cut ** 2]
    Q = P[Pi]; out = []
    for i in cand:
        e = Q - P[i]; inside = (e[:, 0] > 0) & (e[:, 0] ** 2 - (e[:, 1:] ** 2).sum(1) > 1e-12)
        if not inside.any(): out.append(i)
    return np.array(out, int), np.sqrt(tau2[out]) if out else np.array([])
if __name__ == '__main__':
    for rho in (1.0, 4.0):
        P = world(rho, 6.0, 6.0); P = P[np.argsort(P[:, 0])]
        c = np.nonzero((np.abs(P[:, 0] - 5) < 0.5) & (np.linalg.norm(P[:, 1:], axis=1) < 1))[0][:6]
        taus, cnt = [], []
        t0 = time.time()
        for j in c:
            L, tau = links_of(P, j); taus += list(tau); cnt.append(len(L))
        taus = np.array(taus) * rho ** 0.25
        print(f'ρ = {rho}: событий {len(P)}; связей в прошлое на событие (ромб высоты ~11): {np.mean(cnt):.0f}; τ·ρ^¼ связей: '
              f'медиана {np.median(taus):.2f}, 99 % {np.percentile(taus, 99):.2f}, макс {taus.max():.2f}; время {time.time() - t0:.1f} с')

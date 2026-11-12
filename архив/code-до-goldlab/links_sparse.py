#!/usr/bin/env python3
"""ЭКОНОМНЫЙ СЧЁТ СВЯЗЕЙ ЗОЛОТОГО КРИСТАЛЛА 3+1.
У золота τ связи ограничено (≤ 1.93ρ^{−¼}, `links4.py`). Если z лежит в интервале (i, j), то τ(z, j) ≤ τ(i, j) < τ_cut, то есть z —
тоже «ближний кандидат» j. Значит, связь i → j ⇔ i — кандидат j и i не предшествует ни одному другому кандидату j.
Стоимость — квадрат числа кандидатов на событие, а не квадрат числа событий."""
import numpy as np, time
def sparse_links(P, rho, tc_factor=2.1, progress=None):
    """P отсортирован по времени. Возвращает (I, J) — все связи i → j."""
    tc2 = (tc_factor * rho ** -0.25) ** 2; n = len(P); I_, J_ = [], []
    for j in range(1, n):
        if progress and j % 5000 == 0: progress(j, n)
        d = P[j] - P[:j]; tau2 = d[:, 0] ** 2 - (d[:, 1:] ** 2).sum(1)
        c = np.nonzero((d[:, 0] > 0) & (tau2 > 1e-12) & (tau2 < tc2))[0]
        if len(c) == 0: continue
        Q = P[c]; e = Q[None, :, :] - Q[:, None, :]                                   # e[a, b] = Q[b] − Q[a]
        prec = (e[..., 0] > 0) & (e[..., 0] ** 2 - (e[..., 1:] ** 2).sum(-1) > 1e-12)    # a ≺ b
        lk = c[~prec.any(1)]; I_.append(lk); J_.append(np.full(len(lk), j))
    return np.concatenate(I_), np.concatenate(J_)
if __name__ == '__main__':
    import sys; sys.argv = sys.argv[:1]
    from gold4 import points_in_box, r_for_density
    rho, H, Rs = 1.0, 12.0, 2.5; S = Rs + H / 2 + 0.5
    P = points_in_box([(-0.6, H + 0.1), (-S, S), (-S, S), (-S, S)], r_for_density(rho))
    r = np.linalg.norm(P[:, 1:], axis=1); P = P[r <= Rs + np.minimum(np.maximum(P[:, 0], 0) + 0.6, H - P[:, 0])]; P = P[np.argsort(P[:, 0])]
    T0 = time.time(); I_, J_ = sparse_links(P, rho)
    print(f'область hydro4 (ρ = 1, H = 12): событий {len(P)}; связей {len(I_)} (плотный счёт дал 1 046 758); время {time.time() - T0:.0f} с')

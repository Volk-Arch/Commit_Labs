"""КРИСТАЛЛ-НАТИВНОЕ МОРЕ: ОБЕ ВЕТВИ ВРЕМЕНИ НА ПОРЯДКЕ (§782, C3 шаг 1). Порядок ацикличен → запаздывающий марш
даёт нулевые замкнутые петли (моря нет). Двухветвевой пропагатор (прямая+обратная/античастица, тот же τ̂) даёт ненулевые
замкнутые петли = море появляется. Сверка: петля = 2·Σ J0(mτ̂)² по сравнимым парам (аналитика 1+1).
Фермионная статистика/детерминант (полное море) — следующий шаг. Запуск: python sealoop31.py."""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
import numpy as np
from goldlab.world.core import crystal, r_for_density
from goldlab.world.order import causal
from goldlab.world import propagator as Pr

m = float(os.environ.get('M', '0.6')); rho = float(os.environ.get('RHO', '1.0'))
for H in (6, 8):
    X = crystal([(-H, H)] * 2, r_for_density(rho, 2)); X = X[np.argsort(X[:, 0], kind='stable')]
    n = len(X); C = causal(X); tau = Pr.interval_tau(C, n, H, 2)
    K_ret = np.where(C, Pr.weight(tau, m, 'count'), 0.0)
    K_both = Pr.feynman_count(C, n, H, 2, m, tau=tau)
    lr = Pr.closed_loop(K_ret); lb = Pr.closed_loop(K_both)
    ana = 2 * np.sum(Pr.weight(Pr.both_tau(C, tau), m, 'count')[C] ** 2)
    print('H=%d n=%d пар=%d: замкнутая петля запазд=%.6f обе=%.6f аналитика=%.6f отн=%.6f' % (H, n, C.sum(), lr, lb, ana, lb / ana), flush=True)

"""ФЕРМИОННАЯ СТАТИСТИКА И ДЕТЕРМИНАНТ НА ПОРЯДКЕ (§783, C3 шаг 2). Море = замкнутые петли с фермионным знаком (−).
Антисимметричное ядро Дирака A=K−Kᵀ (обе ветви, §782); M=m+A → det M=Π(m²+λ²)>0 (знак-проблемы нет), конденсат tr M⁻¹/n>0.
Разложение log det = n·log m − Σ tr(A^{2j})/(2j·m^{2j}) (замкнутые петли, знак −) сверяется с прямым det при m>‖A‖.
При физической массе (m<‖A‖) ряд расходится — работает прямой det (пересуммирование = производственный метод, HMC).
Запуск: python seadet31.py."""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
import numpy as np
from goldlab.world.core import crystal, r_for_density
from goldlab.world.order import causal
from goldlab.world import propagator as Pr

H = float(os.environ.get('HH', '4')); rho = float(os.environ.get('RHO', '1.0')); m0 = float(os.environ.get('M', '0.6'))
X = crystal([(-H, H)] * 2, r_for_density(rho, 2)); X = X[np.argsort(X[:, 0], kind='stable')]
n = len(X); C = causal(X); tau = Pr.interval_tau(C, n, H, 2)
sd, ld, cond, A = Pr.fermion_det(C, n, H, 2, m0, m0=m0, tau=tau)
mc = 30.0
_, ldc, _, _ = Pr.fermion_det(C, n, H, 2, mc, m0=m0, tau=tau)
ldl, j = Pr.fermion_loops(A, mc)
rel = abs(ldc - ldl) / abs(ldc)
print('ФЕРМИОННЫЙ ДЕТЕРМИНАНТ n=%d: знак=%+d конденсат(m=%.2f)=%.6f; петли vs прямой (m=%g) отн=%.2e циклов=%d' % (n, sd, m0, cond, mc, rel, j), flush=True)

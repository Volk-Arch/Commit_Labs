"""Атом из порядка 3+1 — КАНОН (dirac-doc §33–39, §36; опыт atomorder31). Единый механизм: world/rules31.py + instruments/atom31f.py.
Пять правил канона: свет по связям; частица — вес пары −mJ1(mτ)/(4πτ); остановка — вставка V=2EU−U² при энергии E (неподвижная точка ω(E)=E);
спин — σ·∇U (Паули); поле — счёт событий источника по связям. Веса знают МЕСТНУЮ плотность c=(ρ_xρ_y)^¼/(2π√6). Без среза/нитей/символа/полосы.
Эталон — непрерывная теория ТЕМ ЖЕ прибором (atom31f.cont_level_hinv, окно H, шар R). Сходимость по ρ: 1s +8.3%(ρ=1)→+4.4%(ρ=2)→+0.4%(ρ→∞) (§34).
Запуск: python atomorder31.py [RHO=1] [RR=11] [HH=20] [ALPHA=0.6] [PAULI=0|1]."""
import os, sys, math, time
import numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.world import rules31 as R
from goldlab.instruments import atom31f as Af

T0 = time.time(); g_ = lambda k, d: float(os.environ.get(k, d))
rho = g_('RHO', 1.0); RR = g_('RR', 11.0); HH = g_('HH', 20.0); alpha = g_('ALPHA', 0.6); pauli = g_('PAULI', 0.0)
TAU = (1 + 5 ** .5) / 2; m = 1 / TAU ** 2                          # лёгкий атом без гребёнки (§34/§36)
X = Af.make_world(rho, HH, RR)
print('канон атома из порядка: мир R=%g H=%g ρ=%g → %d событий, m=1/τ²=%.5f, α=%.2f   %.0f с'
      % (RR, HH, rho, len(X), m, alpha, time.time() - T0), flush=True)
W = R.World(X, rho, m, HH, RR); W.order_setup(alpha, r_n=1.0)
print('ядро %d событий; поле из порядка по связям   %.0f с' % (int(np.sum(W.nuc)), time.time() - T0), flush=True)
E = W.level_order(pauli=pauli)
print('уровень 1s%s (неподвижная точка ω(E)=E): %.5f   %.0f с' % (' +спин' if pauli else '', E, time.time() - T0), flush=True)
Af.AL = alpha                                                    # согласовать связь эталона с дискретным прибором
Ec = Af.cont_level_hinv(m, RR, HH, pauli=pauli)
print('эталон непрерывный тем же прибором (α=%.2f): %.5f; отношение %.4f   %.0f с'
      % (alpha, Ec, E / Ec if Ec else float('nan'), time.time() - T0), flush=True)
print('atomorder31 (канон rules31/atom31f): готово', flush=True)

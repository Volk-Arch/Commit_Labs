"""ДИНАМИЧЕСКОЕ МОРЕ НА КРИСТАЛЛЕ ТОЧНЫМ det-Metropolis (§786, C3). Прямое семплирование динамического ансамбля:
предложение связи (SU(3) кик) принимается с min(1, exp(−ΔS_g)·detM_new/detM_old) — БЕЗ фермионной силы и без проблемы
перекрытия (в отличие от перевзвешивания, ESS→1 на большом мире). Рабочий метод малого/среднего мира; HMC-сила (§755,
sea_hmc) имеет остаточный баг (совпадает с действием на 5/8 генераторов) — доотладка для очень больших миров.
Запуск: python seamc31.py."""
import os, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
import numpy as np
from scipy.linalg import expm
from goldlab.world import regions as Wd
from goldlab.physics import ymcrystal as Y

t0 = time.time()
H = float(os.environ.get('HH', '6')); beta = float(os.environ.get('BETA', '3.0')); m = float(os.environ.get('M', '0.1'))
nup = int(os.environ.get('NUP', '400'))
X = Wd.gold31(1.0, 'diamond', H=H).X; g = Y.crystal_graph(X, 1.0)
rng = np.random.default_rng(3)
def Sg(U): return beta * np.sum(1 - Y.plaquette(U, g['D']))
def ld(U): return np.linalg.slogdet(Y.fermion_M(g, U, m))[1]
U = Y.heatbath(g, beta, nsweep=60, seed=0)
Pq = Y.plaquette(U, g['D']).mean()
cur_sg = Sg(U); cur_ld = ld(U); acc = 0; Ps = []
for it in range(nup):
    e = rng.integers(g['E'])
    kick = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    ah = 0.5 * (kick - kick.conj().T); ah -= np.trace(ah) / 3
    Un = U.copy(); Un[e] = expm(0.3 * ah) @ U[e]
    nsg = Sg(Un); nld = ld(Un)
    if np.log(rng.random()) < -(nsg - cur_sg) + (nld - cur_ld):
        U = Un; cur_sg = nsg; cur_ld = nld; acc += 1
    if it >= 100 and it % 10 == 0: Ps.append(Y.plaquette(U, g['D']).mean())
Pd = np.mean(Ps)
print('ДИНАМ-Metropolis N=%d: плакет квенч=%.4f динам=%.4f сдвиг=%+.4f acc=%.2f' % (g['n'], Pq, Pd, Pd - Pq, acc / nup), flush=True)

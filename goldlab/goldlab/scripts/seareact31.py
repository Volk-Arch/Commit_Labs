"""ОБРАТНАЯ РЕАКЦИЯ МОРЯ НА ПОЛЕ НА КРИСТАЛЛЕ (§784, C3 шаг 3). Фермионный детерминант det M[U] (ymcrystal.fermion_M,
ковариантный хоппинг по причинным связям) весит глюонный ансамбль кристалла (ymcrystal.heatbath) — море меняет поле.
Перевзвешивание ⟨P⟩_dyn=⟨P·detM⟩/⟨detM⟩ vs квенченный: сдвиг в верную сторону (+, как sea_det31), но на малом мире в пределах
шума (ESS/перекрытие) — количественно больший мир/HMC. Механизм обратной реакции теперь кристалл-нативный (был решёточный эталон).
Запуск: python seareact31.py."""
import os, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
import numpy as np
from goldlab.world import regions as Wd
from goldlab.physics import ymcrystal as Y

t0 = time.time()
H = float(os.environ.get('HH', '6')); beta = float(os.environ.get('BETA', '3.0')); m = float(os.environ.get('M', '0.1'))
nconf = int(os.environ.get('NCONF', '24'))
X = Wd.gold31(1.0, 'diamond', H=H).X; g = Y.crystal_graph(X, 1.0)
Ps, lds = [], []
for s in range(nconf):
    Uu = Y.heatbath(g, beta, nsweep=60, seed=s)
    Ps.append(Y.plaquette(Uu, g['D']).mean())
    sd, ld = np.linalg.slogdet(Y.fermion_M(g, Uu, m))
    lds.append(ld)
Ps = np.array(Ps); lds = np.array(lds)
w = np.exp(lds - lds.max())
Pq = Ps.mean(); Pd = (Ps * w).sum() / w.sum()
ess = w.sum() ** 2 / (w ** 2).sum(); err = Ps.std() / np.sqrt(ess)
print('ОБРАТНАЯ РЕАКЦИЯ N=%d: плакет квенч=%.4f динам=%.4f сдвиг=%+.4f ±%.4f знак=%+d ESS=%.1f stdlogdet=%.2f' % (g['n'], Pq, Pd, Pd - Pq, err, int(round(sd.real)), ess, lds.std()), flush=True)

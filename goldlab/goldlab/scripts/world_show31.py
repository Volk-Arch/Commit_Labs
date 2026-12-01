"""ПОКАЗАТЬ БОЛЬШОЙ МИР ДЁШЕВО (§777/§780): только формула кристалла (событие ⟺ тень в шаре), БЕЗ приборов/марша.
Перечисление событий O(N) — дёшево; дорогое чтение корреляций (N³) не нужно чтобы ПОКАЗАТЬ мир. Пространственный срез
t≈0, z≈0 → 2D квазикристалл (x,y) scatter. Мир формулой в точке, без измерений.
Запуск: python world_show31.py [HH=20] [RRHO=1.0]."""
import os, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from goldlab.world.core import crystal, r_for_density

H = float(os.environ.get('HH', '20')); rho = float(os.environ.get('RRHO', '1.0'))
r4 = r_for_density(rho, 4)
t0 = time.time(); X = crystal([(-H, H)] * 4, r4); t_enum = time.time() - t0
sl = X[(np.abs(X[:, 0]) < 0.5) & (np.abs(X[:, 3]) < 0.5)]          # срез t≈0, z≈0
t0 = time.time()
fig, ax = plt.subplots(figsize=(8, 8))
ax.scatter(sl[:, 1], sl[:, 2], s=2, c='black', linewidths=0)
ax.set_aspect('equal'); ax.set_xlabel('x'); ax.set_ylabel('y')
ax.set_title('золотой кристалл, срез t≈0,z≈0: %d точек (весь мир N=%d, H=%g)' % (len(sl), len(X), H))
out = os.path.abspath(os.path.join(os.environ.get('GOLDLAB_WORK', os.path.join(os.path.dirname(__file__), '..', '..', 'work')), 'world_show31.png'))
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=110, bbox_inches='tight'); plt.close(fig)
t_plot = time.time() - t0
print('БОЛЬШОЙ МИР БЕЗ ЧТЕНИЯ: N=%d событий перечислено формулой %.2f с; срез %d точек показан %.2f с' % (len(X), t_enum, len(sl), t_plot), flush=True)
print('картинка: %s' % out, flush=True)

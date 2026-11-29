"""ПРИНЦИП АТОМАРНОГО КОММИТА §609 — проба «одно событие = одно независимое изменение» из порядка (§882, B4).
Формальный принцип «порядок запрещает два независимых изменения в одном событии» — правило, не следствие аксиом (§442/§609 ◐).
Проба ключевого звена: независимые изменения = несравнимые (spacelike) события, порядок их не склеивает в одно.
Нити (world.threads) — точки с равными прочими координатами (независимые направления). Замер на кристалле 3+1 (ромб H=12, ρ=1):
сравнимость C[i,j]∨C[j,i] событий на ОДНОЙ нити vs на РАЗНЫХ нитях. Ожидание принципа: одна нить — сравнимы (цепочка),
разные нити — несравнимы (независимые). Итог: одна временная нить сравнима, разные нити в основном несравнимы (~90%),
но ~10% сравнимых пар между нитями → несравнимость НЕ абсолютна, чистого вывода из аксиом нет → принцип ◐.
Запуск: python atomcommit31.py  (HH, RHO, NPAIR)."""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from goldlab.world import regions as Wd
from goldlab.world.order import causal
from goldlab.world.threads import threads

if __name__ == '__main__':
    T0 = time.time()
    H = float(os.environ.get('HH', '12.0')); rho = float(os.environ.get('RHO', '1.0')); npair = int(os.environ.get('NPAIR', '4000'))
    X = Wd.gold31(rho, 'diamond', H=H).X
    X = X[np.argsort(X[:, 0], kind='stable')]
    C = causal(X); n = len(X)
    rng = np.random.default_rng(1)
    same_c = same_t = diff_c = diff_t = 0
    for a in range(4):
        th = threads(X, a)
        if len(th) < 2: continue
        for _ in range(npair):
            g1 = th[rng.integers(len(th))]; g2 = th[rng.integers(len(th))]
            i = g1[rng.integers(len(g1))]; j = g2[rng.integers(len(g2))]
            if i == j: continue
            comp = bool(C[i, j] or C[j, i]); same = np.array_equal(g1, g2)
            if same: same_t += 1; same_c += comp
            else: diff_t += 1; diff_c += comp
    frac = diff_c / max(diff_t, 1)
    print('atomcommit31 принцип §609: N=%d | одна нить сравнимы %d/%d | разные нити сравнимы %d/%d (%.1f%%) | %.0f с'
          % (n, same_c, same_t, diff_c, diff_t, 100 * frac, time.time() - T0), flush=True)
    print('независимые направления в основном несравнимы (%.0f%%), но не абсолютно → «одно событие=одно изменение» поддержано структурой, не выведено из аксиом → ◐' % (100 * (1 - frac)), flush=True)

"""Главный вопрос, шаг 3: скаляр из порядка (Хиггс?) — наблюдаем ли сдвиг окна (фазон) (журнал `track31-doc` §42).
Кандидат на скаляр — сдвиг окна s (|s| не меняется двойником Лоренца). Хиггс должен иметь наблюдаемое значение в вакууме. Квазикристаллы с разными сдвигами окна
локально неразличимы (одни и те же узоры с теми же частотами) — тогда глобальный фазон ненаблюдаем, как сдвиг всего мира, и Хиггсом быть не может.
Проверка: миры ядра с разными сдвигами окна — плотность, число связей на событие, частоты типов коротких связей, счёт интервалов (вдали от края ромба)."""
import os, sys, math, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab import worlds as Wd
from goldlab.core import r_for_density
if __name__ == '__main__':
    rho = 4.0; H = float(os.environ.get('HW', '9')); r = r_for_density(rho, 4); rs = np.random.default_rng(3)
    shifts = [np.zeros(4)] + [rs.normal(size=4) * 0.45 * r / 2 for _ in range(3)]
    for s in shifts:
        w = Wd.gold31(rho, 'diamond', H=H, shift=list(s)); X = w.X; n = len(X)
        d = X[None] - X[:, None]; C = (d[..., 0] > 0) & (d[..., 0] ** 2 - (d[..., 1:] ** 2).sum(-1) > 1e-12); N = C.astype(np.float32) @ C.astype(np.float32); L = C & (N < 0.5)
        inner = np.abs(X[:, 0]) + np.linalg.norm(X[:, 1:], axis=1) < H / 2 - 2.5
        lk = (L | L.T).sum(1)[inner]; tp = np.sqrt(np.maximum(d[..., 0] ** 2 - (d[..., 1:] ** 2).sum(-1), 0))
        ii, jj = np.nonzero(L & inner[:, None]); tl = tp[ii, jj]
        print('сдвиг окна |s| = %.3f (r = %.3f): событий %d; связей на внутреннее событие %.2f ± %.2f; доля связей с τ < 0.35: %.3f, медиана τ связи %.3f'
              % (np.linalg.norm(s), r, n, lk.mean(), lk.std() / math.sqrt(len(lk)), (tl < 0.35).mean(), np.median(tl)), flush=True)

"""§479: «одно изменение — одно событие» из порядка? Мир: толстые (t, x) + две тонкие плоскости (y₁, y₂), (y₃, y₄) — то же правило окна (core.crystal), порядок — конус по всем осям.
Звено (link) — пара i ≺ j без событий между ними. Для каждого звена: какие тонкие плоскости меняются (сдвиг координаты) и у каких переворачивается бит (тень плоскости по ту или эту
сторону круга r/τ). Сравнение «обе плоскости сразу» с независимостью и с причинными парами, которые не звенья."""
import os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from goldlab.world.core import crystal, precedes, TAU, TAU_, SI
r = float(os.environ.get('R', 1.4)); H = float(os.environ.get('H', 20))
X = crystal([(0, H), (-H / 2, H / 2)] + [(-r, r)] * 4, r); n = len(X)
# тень каждой координаты восстанавливаем по решётке: c = a + bτ ⇒ тень a + bτ′ (core.crystal её не возвращает)
S = np.zeros_like(X)
for k in range(X.shape[1]):
    col = X[:, k] / (np.sqrt(TAU) if k == 0 else 1.0)
    best = np.full(n, np.inf); sh = np.zeros(n)
    for b in range(-40, 41):
        a = np.round(col - b * TAU); err = np.abs(a + b * TAU - col); ok = err < best; best[ok] = err[ok]; sh[ok] = (a + b * TAU_)[ok]
    S[:, k] = sh * (SI if k == 0 else 1.0)
assert np.all((S ** 2).sum(1) <= r * r + 1e-6), 'тень восстановлена неверно'
C = precedes(X); Ci = C.astype(np.int32); L = C & ((Ci @ Ci) == 0)
I, J = np.nonzero(L); Pi, Pj = np.nonzero(C & ~L)
def stats(I, J, name):
    ch = np.stack([np.any(np.abs(X[I][:, 2 + 2 * p:4 + 2 * p] - X[J][:, 2 + 2 * p:4 + 2 * p]) > 1e-9, 1) for p in range(2)], 1)
    bit = lambda idx, p: (S[idx][:, 2 + 2 * p] ** 2 + S[idx][:, 3 + 2 * p] ** 2) >= (r / TAU) ** 2
    fl = np.stack([bit(I, p) != bit(J, p) for p in range(2)], 1)
    for lab, M in (('сдвиг координаты', ch), ('переворот бита', fl)):
        p1, p2 = M[:, 0].mean(), M[:, 1].mean(); both = (M[:, 0] & M[:, 1]).mean(); one = (M[:, 0] ^ M[:, 1]).mean()
        print('  %-24s %-18s: ни одной %.3f, одна %.3f, обе %.3f; независимо обе было бы %.3f (отношение %.2f)' % (name, lab, (~M[:, 0] & ~M[:, 1]).mean(), one, both, p1 * p2, both / (p1 * p2) if p1 * p2 else np.nan))
print('мир (t, x) + две тонкие плоскости, r = %.2f: событий %d, звеньев %d, причинных пар не звеньев %d' % (r, n, len(I), len(Pi)))
stats(I, J, 'звенья'); rng = np.random.default_rng(0); k = rng.choice(len(Pi), min(len(Pi), 200000), replace=False); stats(Pi[k], Pj[k], 'не звенья (контроль)')

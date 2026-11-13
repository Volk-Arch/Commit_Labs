"""Форма среза внутри вещества, прочитанная порядком (журнал track31-doc §511): звезда постоянной плотности (внутренний Шварцшильд) — срез вложен винтом в объемлющее
пространство кристалла (world.bent), события — то же правило окна, расстояния на срезе — из порядка (slice_build: антицепь, общее будущее, кратчайший путь).
Линейка из порядка видит пространственную часть метрики: радиальные пары растянуты сильнее касательных на ½(h − 1); внутри вещества по Эйнштейну ½(h − 1) = m(r)/r, m(r) = M·r³/R³ —
масса внутри r (растёт как r²); если бы вся масса была в центре — M/r (падает с r). Мера: разность «радиальные − касательные» в δ = D/|Δx| − 1 по корзинам радиуса, звезда минус
плоский мир (та же машина, тот же ромб; вычитает свою анизотропию прибора).
Запуск: python star31.py   (RHO = 8, HH = 6, RR = 3.5, MM = 0.5, RS = 4, OMEGA = 1.5, SEEDS = 0,1,2)."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from goldlab.instruments import bent as IB
from goldlab.world import bent as WB
from goldlab.instruments.slice import slice_build
rho = float(os.environ.get('RHO', '8')); h = float(os.environ.get('HH', '6')); R = float(os.environ.get('RR', '3.5')); M = float(os.environ.get('MM', '0.5')); Rs = float(os.environ.get('RS', '4'))
om = float(os.environ.get('OMEGA', '1.5')); seeds = [int(v) for v in os.environ.get('SEEDS', '0,1,2').split(',')]; T = float(os.environ.get('TS', '2')); T0 = time.time()
star = IB.star(M, Rs, om); r = star['r']; flat = WB.embed(r, np.ones_like(r), np.ones_like(r), om); BINS = [(0.8, 1.6), (1.6, 2.4), (2.4, 3.2)]
print('звезда M = %g, R = %g (2M/R = %.2f), ω = %g; мир ρ = %g, ромб полувысоты %g вокруг центра, срез r < %g' % (M, Rs, 2 * M / Rs, om, rho, h, R), flush=True)
def aniso(B):
    XA = np.array(B['XA']); x = XA[:, 1:4]; iu = np.triu_indices(len(x), 1); dx = x[iu[1]] - x[iu[0]]; L = np.linalg.norm(dx, axis=1); mid = 0.5 * (x[iu[1]] + x[iu[0]])
    rm = np.linalg.norm(mid, axis=1); c2 = (np.abs((dx * mid).sum(1)) / np.maximum(L * rm, 1e-12)) ** 2; D = np.array(B['Dord'])[iu]; out = []
    for lo, hi in BINS:
        ok = (L > 1.2) & (L < 3.5) & (rm > lo) & (rm < hi) & np.isfinite(D); d = D[ok] / L[ok] - 1; out.append(d[c2[ok] > 0.8].mean() - d[c2[ok] < 0.2].mean())
    return np.array(out)
A = {}
for tag, tab in (('звезда', star), ('плоский', flat)):
    for s in seeds:
        X = IB.world(tab, om, np.zeros(4), h, rho, seed=s); a = aniso(slice_build(rho, h, R, T, X=X)); A.setdefault(tag, []).append(a)
        print('   %-8s мир %d (%d событий): радиальные − касательные по r: %s   %.0f с' % (tag, s, len(X), ' '.join('%+.4f' % v for v in a), time.time() - T0), flush=True)
st, fl = np.array(A['звезда']), np.array(A['плоский']); dif = st.mean(0) - fl.mean(0); err = np.sqrt(st.var(0, ddof=1) / len(st) + fl.var(0, ddof=1) / len(fl))
rc = np.array([(a + b) / 2 for a, b in BINS]); u_in = M * rc ** 2 / Rs ** 3; u_pt = M / rc
print('ИТОГ: звезда − плоский по r ≈ %s:' % ' / '.join('%.1f' % v for v in rc))
print('   порядок:                 %s' % ' / '.join('%+.4f ± %.4f' % (d, e) for d, e in zip(dif, err)))
print('   Эйнштейн, m(r)/r внутри: %s' % ' / '.join('%.4f' % v for v in u_in))
print('   «вся масса в центре» M/r: %s' % ' / '.join('%.4f' % v for v in u_pt))
w = 1 / err[1:] ** 2; print('   отношение порядок / m(r)/r (две внешние корзины, взвешенно): %.2f ± %.2f' % (((dif[1:] / u_in[1:]) * w).sum() / w.sum(), 1 / math.sqrt((w * u_in[1:] ** 2).sum())))

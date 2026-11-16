"""Форма среза внутри вещества, прочитанная порядком (журнал track31-doc §511): звезда постоянной плотности (внутренний Шварцшильд) — срез вложен винтом в объемлющее
пространство кристалла (world.bent), события — то же правило окна, расстояния на срезе — из порядка (slice_build: антицепь, общее будущее, кратчайший путь).
Линейка из порядка видит пространственную часть метрики: радиальные пары растянуты сильнее касательных на ½(h − 1); внутри вещества по Эйнштейну ½(h − 1) = m(r)/r, m(r) = M·r³/R³ —
масса внутри r (растёт как r²); если бы вся масса была в центре — M/r (падает с r). Мера: разность «радиальные − касательные» в δ = D/|Δx| − 1 по корзинам радиуса, звезда минус
плоский мир (та же машина, тот же ромб; вычитает свою анизотропию прибора).
Запуск: python star31.py   (RHO = 8, HH = 6, RR = 3.5, MM = 0.3, RS = 3, OMEGA = 0.25, SEEDS = 0–5).
Ромб — ромб порядка мира (world.bent.order_diamond, §536): вершины — места среза, свет в звезде медленнее, поэтому мир звезды строится выше (world.bent.diamond_size): ромб его порядка того же собственного 4-объёма, что плоский."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from goldlab.instruments import bent as IB
from goldlab.world import bent as WB
from goldlab.instruments.slice import slice_build
rho = float(os.environ.get('RHO', '8')); h = float(os.environ.get('HH', '6')); R = float(os.environ.get('RR', '3.5')); M = float(os.environ.get('MM', '0.3')); Rs = float(os.environ.get('RS', '3'))
if 'BODY' in os.environ:                                                         # тело — частицы, M — из G мира (§538)
    from goldlab.instruments.bent import body_from_env
    (NB, M), = body_from_env(rho); print('звезда: %.3g частиц %s → M = %.4f (G мира)' % (NB, os.environ.get('SORT', 'e'), M), flush=True)

om = float(os.environ.get('OMEGA', '0.25')); seeds = [int(v) for v in os.environ.get('SEEDS', '0,1,2,3,4,5').split(',')]; T = float(os.environ.get('TS', '2')); T0 = time.time()
star = IB.star(M, Rs, om); r = star['r']; flat = WB.embed(r, np.ones_like(r), np.ones_like(r), om); BINS = [(0.8, 1.6), (1.6, 2.4), (2.4, 3.2)]
hs = WB.diamond_size(star, np.zeros(4), h)          # мир звезды выше: ромб её порядка того же собственного 4-объёма, что плоский ромб h (§536)
print('звезда M = %g, R = %g (2M/R = %.2f), ω = %g; мир ρ = %g, ромб полувысоты %g вокруг центра, срез r < %g' % (M, Rs, 2 * M / Rs, om, rho, h, R), flush=True)
def aniso(B, tab):
    """мера анизотропии без общей калибровки длины: a = ln(⟨D/L⟩ радиальных / ⟨D/L⟩ касательных) по корзинам радиуса; рядом — то же по точной собственной длине
    тех же пар (прямой отрезок, ds² = h(r)(r̂·dx)² + |dx|² − (r̂·dx)², 24 узла) — ожидание Эйнштейна на тех же парах, а не первая степень m/r."""
    XA = np.array(B['XA']); x = XA[:, 1:4]; iu = np.triu_indices(len(x), 1); dx = x[iu[1]] - x[iu[0]]; L = np.linalg.norm(dx, axis=1); mid = 0.5 * (x[iu[1]] + x[iu[0]])
    rm = np.linalg.norm(mid, axis=1); c2 = (np.abs((dx * mid).sum(1)) / np.maximum(L * rm, 1e-12)) ** 2; D = np.array(B['Dord'])[iu]; out, exp = [], []
    for lo, hi in BINS:
        ok = np.nonzero((L > 1.2) & (L < 3.5) & (rm > lo) & (rm < hi) & np.isfinite(D))[0]; rad, tan = c2[ok] > 0.8, c2[ok] < 0.2
        q = D[ok] / L[ok]; out.append(math.log(q[rad].mean() / q[tan].mean()))
        u = (np.arange(24) + 0.5) / 24; P = x[iu[0]][ok][:, None, :] + u[None, :, None] * dx[ok][:, None, :]; rr = np.linalg.norm(P, axis=2)
        cr = (P * dx[ok][:, None, :]).sum(2) / np.maximum(rr * L[ok][:, None], 1e-12); hh = np.interp(rr, tab['r'], tab['h'])
        lt = np.sqrt(hh * cr ** 2 + 1 - cr ** 2).mean(1); exp.append(math.log(lt[rad].mean() / lt[tan].mean()))
    return np.array(out), np.array(exp)
A, E = {}, {}
for tag, tab in (('звезда', star), ('плоский', flat)):
    for s in seeds:
        X = IB.world(tab, om, np.zeros(4), hs if tag == 'звезда' else h, rho, seed=s, diamond=True); B = slice_build(rho, h, R, T, X=X); a, e = aniso(B, tab); A.setdefault(tag, []).append(a); E.setdefault(tag, []).append(e)
        hi = (B['n'] / (rho * math.pi ** 1.5 / math.gamma(2.5) / 2)) ** 0.25            # полувысота интервала порядка по числу событий: ρ·vol₄(2h) = n
        print('   %-8s мир %d (%d событий, в интервале порядка %d, полувысота %.2f): радиальные − касательные по r: %s   %.0f с' % (tag, s, len(X), B['n'], hi, ' '.join('%+.4f' % v for v in a), time.time() - T0), flush=True)
st, fl = np.array(A['звезда']), np.array(A['плоский']); dif = st.mean(0) - fl.mean(0); err = np.sqrt(st.var(0, ddof=1) / len(st) + fl.var(0, ddof=1) / len(fl))
ee = np.array(E['звезда']).mean(0) - np.array(E['плоский']).mean(0)
rc = np.array([(a + b) / 2 for a, b in BINS]); u_in = M * rc ** 2 / Rs ** 3; u_pt = M / rc
print('ИТОГ: звезда − плоский, ln(радиальные / касательные) по r ≈ %s:' % ' / '.join('%.1f' % v for v in rc))
print('   порядок:                              %s' % ' / '.join('%+.4f ± %.4f' % (d, e) for d, e in zip(dif, err)))
print('   Эйнштейн, собственные длины тех пар:  %s' % ' / '.join('%.4f' % v for v in ee))
print('   (первая степень: m(r)/r внутри %s; «вся масса в центре» M/r %s)' % (' / '.join('%.4f' % v for v in u_in), ' / '.join('%.4f' % v for v in u_pt)))
w = 1 / err[1:] ** 2; print('   отношение порядок / Эйнштейн (две внешние корзины, взвешенно): %.2f ± %.2f' % (((dif[1:] / ee[1:]) * w).sum() / w.sum(), 1 / math.sqrt((w * ee[1:] ** 2).sum())))
print('   рост: корзина 2.8 минус 1.2 — порядок %+.4f ± %.4f, Эйнштейн %+.4f' % (dif[2] - dif[0], math.hypot(err[2], err[0]), ee[2] - ee[0]))

"""К7м-угол: энергия моря и массы трёх видов по углу φ в плоскости расщепления спаривания (среднее ε = 0.01, |Δ| = ρ): Δ = ρ·(cos φ·(1,1,−2)/√6 + sin φ·(1,−1,0)/√2);
φ = 0 — «две плоскости одинаковы, третья иначе» (S₃ → S₂), φ = 90° — «одна плоскость нетронута» (журнал `track31-doc` §150)."""
import os, sys, math, numpy as np
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
src = open(os.path.join(_D, 'vac3_31.py'), encoding='utf-8').read().split("E0, m0 = evalE")[0]
exec(src)
E0, _ = evalE(np.array([0.01, 0.01, 0.01]))
u1 = np.array([1, 1, -2]) / math.sqrt(6); u2 = np.array([1, -1, 0]) / math.sqrt(2)
for rho in [float(x) for x in os.environ.get('RHOS', '0.1,0.2').split(',')]:
    rows = []
    for ph in np.radians([0, 10, 20, 30, 40, 50, 60, 90]):
        E, m = evalE(0.01 + rho * (math.cos(ph) * u1 + math.sin(ph) * u2)); ms = np.sort(m); rows.append((math.degrees(ph), E - E0, m))
        print('ρ = %.2f, φ = %4.0f°: ΔE = %+.3f; массы видов %s; отношения %.1f / %.1f' % (rho, math.degrees(ph), E - E0, ' '.join('%.2e' % x for x in m), ms[1] / ms[0], ms[2] / ms[1]), flush=True)
    i = int(np.argmin([r[1] for r in rows])); print('К7м-угол-итог. ρ = %.2f: минимум энергии при φ = %.0f° (разброс по углу %.2f из %.1f)' % (rho, rows[i][0], max(r[1] for r in rows) - min(r[1] for r in rows), abs(rows[i][1])), flush=True)

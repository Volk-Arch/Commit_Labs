"""М2 в каноне 1+1 (журнал `track31-doc` §238): одно поле, одно правило остановок с весом по глубине тени — сколько масс (полюсов)? Машина массы-дефекта dirac §50
(`code/algebra/phason_mass.py`): остановки только на событиях с тенью в круге r·τ^{−k} дают m_k = √(κρ_k). Здесь все глубины сразу: вес события b(e) = −κ·(число вложенных кругов,
содержащих его тень, k = 0…K). Если частота покоя одна — одно поле даёт одну частицу (как §231 в 10D); если несколько (m_0, m_1, …) — одно поле несёт «поколения».
Отклик подгоняется суммой нескольких мод (fit_modes с затравками на всех ожидаемых частотах)."""
import os, sys, math, numpy as np
os.environ.setdefault('RHO', '4'); os.environ.setdefault('TT', '40'); os.environ.setdefault('XH', '20')
src = open('/home/claude/code/algebra/phason_mass.py', encoding='utf-8').read(); src = src[:src.index("print('эталон")]
g = {'__name__': 'pm'}; exec(compile(src, 'phason_mass.py', 'exec'), g)
response, fit_modes, Wsh, r, TAU, kap, n, T, Xh = g['response'], g['fit_modes'], g['Wsh'], g['r'], g['TAU'], g['kap'], g['n'], g['T'], g['Xh']
KMAX = int(os.environ.get('KN', '3'))
depth = sum((Wsh <= (r * TAU ** (-k)) ** 2).astype(float) for k in range(KMAX))
rk = [((Wsh <= (r * TAU ** (-k)) ** 2).sum() / (T * 2 * Xh)) for k in range(KMAX)]
mk = [math.sqrt(kap * x) for x in rk]; msum = math.sqrt(kap * sum(rk))
print('ожидаемые частоты по слоям √(κρ_k): %s; если всё в одно — √(κΣρ_k) = %.4f' % (' '.join('%.4f' % x for x in mk), msum), flush=True)
for nm, stop, b in (('все глубины, вес ∝ числу кругов', depth > 0, -kap * depth), ('только слой 1', Wsh <= (r / TAU) ** 2, -kap * np.ones(n))):
    tt, Y = response(stop, b if np.ndim(b) else b, 0.0)
    guesses = sorted(set([round(x, 4) for x in mk] + [round(msum, 4)]))
    om, ga, amp, rel = fit_modes(tt, Y, [x for m_ in guesses for x in (m_, -m_)] + [0.0], bound_g=0.3)
    o = np.argsort(-amp)
    print('%s: моды (частота, затухание, амплитуда): %s; невязка %.3f' % (nm, '; '.join('%.4f, %.3f, %.3f' % (abs(om[i]), ga[i], amp[i]) for i in o[:6]), rel), flush=True)
    # спектр Фурье отклика (контроль числа пиков)
    y = Y.mean(0); w = np.linspace(0.05, 2.0, 400); F = np.abs(np.array([np.trapezoid(y * np.exp(-1j * wi * tt), tt) for wi in w]))
    pk = [i for i in range(1, len(w) - 1) if F[i] > F[i - 1] and F[i] > F[i + 1] and F[i] > 0.15 * F.max()]
    print('   пики Фурье: %s' % ' '.join('%.3f (%.2f)' % (w[i], F[i] / F.max()) for i in pk), flush=True)
print('одно поле 1+1: готово')

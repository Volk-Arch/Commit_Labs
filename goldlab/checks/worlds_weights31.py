"""Вес семейства всего мира (нули мира из 5917 меток) на метках каждого из 18 тонких миров — лестница полюса (track31 §230) по всем мирам, а не только по слоям r_k = R·τ^{-k}.
Считает нули мира 5917 заново тем же оператором (функции из worlds_overlap31). Запуск из goldlab: PYTHONUTF8=1 python checks/worlds_weights31.py"""
import os, sys, numpy as np
_H = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(_H, 'worlds_overlap31.py'), encoding='utf-8').read(); src = src[:src.index('worlds = []; ZS = []')]
g = {'__file__': os.path.join(_H, 'worlds_overlap31.py'), '__name__': 'wo'}; exec(compile(src, 'worlds_overlap31.py', 'exec'), g)
n, d, y2, R2, TAU, sh, edges = g['n'], g['d'], g['y2'], g['R2'], g['TAU'], g['sh'], g['edges']
Zw, gap = g['zeros_world'](np.arange(n)); P = (np.abs(Zw.reshape(n, d, -1)) ** 2).sum((1, 2)) / Zw.shape[1]
print('семейство всего мира: нулей %d, щель %.3f; слои r_1² = %.3f, r_2² = %.3f, r_3² = %.3f' % (Zw.shape[1], gap, R2 / TAU ** 2, R2 / TAU ** 4, R2 / TAU ** 6))
print('вес семейства на метках мира i (|y′|² < порог) — лестница полюса; и вес самой оболочки |y′|² = sh_i:')
for i in range(len(sh)):
    lo, hi = edges[i], edges[i + 1]; m_ = y2 < (lo + hi) / 2; w = float(P[m_].sum()); shell = float(P[np.abs(y2 - sh[i]) < 1e-9].sum())
    print('мир %2d  r_b² ≤ %.3f  меток %5d  вес %.3e   оболочка %.3f: %.3e' % (i, lo, int(m_.sum()), w, sh[i], shell))

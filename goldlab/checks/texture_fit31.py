"""Две проверки поверх texture31: (а) фаза между 10 и 15 при 10 на ВНУТРЕННИХ оболочках подкристалла (где его любит море) — миры 245 и 13, плотно по Намбу;
(б) подгонка амплитуд текстуры (a_k для 10 ровного на мире k, b_k для 15 на ободе k, фазы 0/π или фиксированная 90°) под наблюдаемые отношения лептон/кварк по поколениям
на масштабе объединения (цель: тяжёлое ≈ 1.5, среднее ≈ 4, лёгкое ≈ 0.4; грубо из m_τ/m_b, m_μ/m_s, m_e/m_d при M_GUT) — чтобы знать, достижима ли картина в принципе
и что для неё нужно. Запуск из goldlab: PYTHONUTF8=1 python checks/texture_fit31.py"""
import os, sys, itertools, numpy as np, scipy.linalg as la, scipy.optimize as opt
_H = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(_H, 'texture31.py'), encoding='utf-8').read(); src = src[:src.index("AMPS = os.environ")]
g = {'__file__': os.path.join(_H, 'texture31.py'), '__name__': 'tx'}; exec(compile(src, 'texture31.py', 'exec'), g)
T10, T15, W, masses, y2, edges, n, d, U, J = g['T10'], g['T15'], g['W'], g['masses'], g['y2'], g['edges'], g['n'], g['d'], g['U'], g['J']
# (а) фаза при 10 на внутренних оболочках
for wi in (4, 1):
    lo, hi = edges[wi], edges[wi + 1]; ls = np.where(y2 < (lo + hi) / 2)[0]; m = len(ls); H = g['g']['thin_H'](ls).toarray(); E0 = -0.5 * np.abs(la.eigvalsh(H)).sum()
    shells = sorted(set(np.round(y2[ls], 9))); rim = (np.abs(y2[ls] - shells[-1]) < 1e-9).astype(float); inner = (y2[ls] < shells[-1] - 1e-9).astype(float)
    def E(r, phi, p10, A=0.3):
        Dl = A * (np.kron(np.diag(p10), U) + r * np.exp(1j * phi) * np.kron(np.diag(rim), U @ J)); Hb = np.block([[H, Dl], [Dl.conj().T, -H.conj()]]); return -0.25 * np.abs(la.eigvalsh((Hb + Hb.conj().T) / 2)).sum() - E0
    for r in (0.5, 1.0, 2.0):
        print('(а) мир %d, 10 на внутренних оболочках (%d меток), 15 на ободе, β/a = %.1f: ΔE при фазе 0/30/60/90/120/150/180°: %s' % (len(ls), int(inner.sum()), r, ' '.join('%.3f' % E(r, np.deg2rad(ph), inner) for ph in (0, 30, 60, 90, 120, 150, 180))), flush=True)
# (б) подгонка отношений
TARGET = np.array([1.5, 4.0, 0.4]); keys = list(W)
def ratios(a, b, phi):
    res = masses(a, b, phi); ml, mq = res['лептон'][0], res['кварк'][0]; return ml / np.maximum(mq, 1e-12), ml, mq
def loss(x, phis):
    a = x[:3]; b = x[3:6]; r, ml, mq = ratios(a, b, phis); return float(((np.log(r) - np.log(TARGET)) ** 2).sum())
best = {}
rng = np.random.default_rng(0)
for nm, phis_list in (('фазы 0/π (вещественные)', list(itertools.product((0.0, np.pi), repeat=3))), ('фаза 90° у всех', [(np.pi / 2,) * 3]), ('фаза 0 у всех', [(0.0,) * 3])):
    bb = None
    for phis in phis_list:
        for trial in range(12):
            x0 = rng.uniform(0.05, 1.5, 6); r_ = opt.minimize(loss, x0, args=(np.array(phis),), method='Nelder-Mead', options={'maxiter': 4000, 'xatol': 1e-6, 'fatol': 1e-9})
            if bb is None or r_.fun < bb[0]: bb = (r_.fun, r_.x, phis)
    f, x, phis = bb; r, ml, mq = ratios(x[:3], x[3:6], np.array(phis))
    print('(б) %s: лучшая невязка %.4f; a = %s, b = %s, фазы = %s; отношения l/q %s (цель %s); массы лептонов %s, кварков %s' % (
        nm, f, ' '.join('%.2f' % v for v in x[:3]), ' '.join('%.2f' % v for v in x[3:6]), ' '.join('%.0f°' % np.rad2deg(p) for p in phis), ' '.join('%.2f' % v for v in r), ' '.join('%.1f' % v for v in TARGET), ' '.join('%.3f' % v for v in ml), ' '.join('%.3f' % v for v in mq)), flush=True)
print('готово', flush=True)

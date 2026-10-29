"""Зависит ли глубинный профиль нулевых мод (семейства) от сектора поворота? Если бы веса нулей в окнах глубины 1, 2 различались по модам (угловой момент в плоскостях —
меньше веса в центре), расщепление сортов τ^±2.5 (§12а) могло бы быть «сколько плоскостей вращается». Для миров 13, 245, 5917: 8 нулей (4 ⊕ 4̄ по Γ₇), профиль |Z|² по меткам
(сумма по спинору), доля профиля в окнах |y′|² < R²τ⁻² и < R²τ⁻⁴ и на ободе мира — по каждой моде; разброс по модам. Запуск из goldlab: PYTHONUTF8=1 python checks/zsect31.py [WORLDS=1,4,17]"""
import os, sys, time, numpy as np, scipy.linalg as la
t0 = time.time(); _H = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(_H, 'texture2_31.py'), encoding='utf-8').read(); src = src[:src.index("W = [17, 4, 1]")]
g = {'__file__': os.path.join(_H, 'texture2_31.py'), '__name__': 'tx'}; exec(compile(src, 'texture2_31.py', 'exec'), g)
n, d, y2, edges, g7, proj, zw, R2, TAU = g['n'], g['d'], g['y2'], g['edges'], g['g7'], g['proj'], g['g']['zeros_world'], g['g']['R2'], g['g']['TAU']
NAMES = {1: '13', 4: '245', 17: '5917'}
for wi in [int(x) for x in os.environ.get('WORLDS', '1,4,17').split(',')]:
    lo, hi = edges[wi], edges[wi + 1]; ls = np.where(y2 < (lo + hi) / 2)[0]; Zw, gap = zw(ls); Zw = np.asarray(Zw, dtype=complex)
    def chir(sgn):
        u, s, vh = la.svd(proj((np.eye(d) + sgn * g7) / 2, Zw), full_matrices=False); return u[:, :int((s > 1e-6).sum())]
    Z = np.hstack([chir(+1), chir(-1)]); prof = (np.abs(Z.reshape(n, d, -1)) ** 2).sum(1)      # n × 8
    s_ = sorted(set(np.round(y2[ls], 9)))[-1]; rim = np.abs(y2 - s_) < 1e-9
    rows = []
    for k, cond in (('окно τ⁻²', y2 < R2 * TAU ** -2), ('окно τ⁻⁴', y2 < R2 * TAU ** -4), ('обод мира', rim), ('центр', y2 < 1e-9)):
        fr = prof[cond].sum(0) / prof.sum(0); rows.append((k, fr))
    print('мир %s: нулей %d, щель %.3f; доли профиля по модам (8 нулей: 4 с Γ₇ = +1, 4 с −1):' % (NAMES.get(wi, wi), Z.shape[1], gap))
    for k, fr in rows: print('   %-10s %s   разброс max/min = %.4f' % (k, ' '.join('%.4f' % v for v in fr), fr.max() / max(fr.min(), 1e-300) if fr.min() > 0 else float('nan')))
    # попарная близость профилей
    P = prof / prof.sum(0); dev = max(np.abs(P[:, i] - P[:, j]).sum() for i in range(8) for j in range(8))
    print('   наибольшее расхождение профилей двух мод Σ|p_i − p_j| = %.2e; %.0f с' % (dev, time.time() - t0), flush=True)

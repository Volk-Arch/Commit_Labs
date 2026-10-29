"""Знак (фаза) 15-части обода относительно 10-части в каждом мире — по нулевым модам, без постулата. Для мира w: нули Z (Γ₇ = ±1 проекцией, как texture2_31),
лептонные главные векторы ℓ, r; Y10 = ℓᵀ(1⊗U)†r, Y10об = ℓᵀ(обод⊗U)†r, Y15об = ℓᵀ(обод⊗UJ)†r; печать отношений Y10об/Y10 (вес обода, контроль: вещественно > 0)
и Y15об/Y10об (клебш с фазой: лептон ±3/2·e^{iφ}); то же для кварковой части (коэффициент проекции Y15 на Y10 в 4×4). Сравнение φ между мирами 245 и 13 —
и есть вопрос «переворачивается ли знак 15-части от обода к ободу». Запуск из goldlab: PYTHONUTF8=1 python checks/rimsign31.py [WORLDS=1,2,3,4]"""
import os, sys, time, itertools, numpy as np, scipy.linalg as la
t0 = time.time(); _H = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(_H, 'texture2_31.py'), encoding='utf-8').read(); src = src[:src.index("W = [17, 4, 1]")]
g = {'__file__': os.path.join(_H, 'texture2_31.py'), '__name__': 'tx'}; exec(compile(src, 'texture2_31.py', 'exec'), g)
n, d, y2, edges, G6, g7, U, J, Plep, Pq, app, proj, zw = g['n'], g['d'], g['y2'], g['edges'], g['G6'], g['g7'], g['U'], g['J'], g['Plep'], g['Pq'], g['app'], g['proj'], g['g']['zeros_world']
NAMES = {1: '13', 2: '73', 3: '85', 4: '245', 5: '365', 6: '605'}
def fmt(z): z = complex(np.asarray(z).ravel()[0]); return '%.4f∠%+4.0f°' % (abs(z), np.degrees(np.angle(z)))
for wi in [int(x) for x in os.environ.get('WORLDS', '1,2,3,4').split(',')]:
    lo, hi = edges[wi], edges[wi + 1]; ls = np.where(y2 < (lo + hi) / 2)[0]; Zw, gap = zw(ls); Zw = np.asarray(Zw, dtype=complex)
    def chir(sgn):
        u, s, vh = la.svd(proj((np.eye(d) + sgn * g7) / 2, Zw), full_matrices=False); return u[:, :int((s > 1e-6).sum())]
    ZLw, ZRw = chir(+1), chir(-1); mask = (y2 < (lo + hi) / 2).astype(float); s_ = sorted(set(np.round(y2[ls], 9)))[-1]; rim = ((np.abs(y2 - s_) < 1e-9) & (y2 < (lo + hi) / 2)).astype(float)
    _, sl, vh = la.svd(proj(Plep.conj(), ZLw), full_matrices=False); lv = ZLw @ vh[0].conj()
    _, sr, vh = la.svd(proj(Plep, ZRw), full_matrices=False); rv = ZRw @ vh[0].conj()
    y10 = lv.T @ app(mask, U, rv); y10r = lv.T @ app(rim, U, rv); y15r = lv.T @ app(rim, U @ J, rv); y15m = lv.T @ app(mask, U @ J, rv)
    Q10 = ZLw.T @ app(mask, U, proj(Pq, ZRw)); Q10r = ZLw.T @ app(rim, U, proj(Pq, ZRw)); Q15r = ZLw.T @ app(rim, U @ J, proj(Pq, ZRw)); Q15m = ZLw.T @ app(mask, U @ J, proj(Pq, ZRw))
    def coef(A, B): c = np.vdot(A, B) / np.vdot(A, A); return c, la.norm(B - c * A) / la.norm(B)
    cq10r, r1 = coef(Q10, Q10r); cq15r, r2 = coef(Q10r, Q15r); cq15m, r3 = coef(Q10, Q15m)
    print('мир %4s (%d меток, обод |y′|² = %.3f: %d меток = %.3f; нулей %d/%d, щель %.3f): лептон: Y10 = %s, обод/все (10) = %s, 15об/10об = %s, 15все/10все = %s; кварк (проекция, остаток): обод/все = %s (%.1e), 15об/10об = %s (%.1e), 15все/10все = %s (%.1e)   %.0f с' % (
        NAMES.get(wi, wi), len(ls), s_, int(rim.sum()), rim.sum() / mask.sum(), ZLw.shape[1], ZRw.shape[1], gap, fmt(y10), fmt(y10r / y10), fmt(y15r / y10r), fmt(y15m / y10), fmt(cq10r), r1, fmt(cq15r), r2, fmt(cq15m), r3, time.time() - t0), flush=True)

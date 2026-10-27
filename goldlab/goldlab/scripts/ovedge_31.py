"""К7с: стена — это край окна? Ответ счёта: не сам край, а слой окна, где локальная масса Вильсона (растёт к краю, потому что вес окна w → 0) равна M. (журнал `track31-doc` §154). Где живут нули перекрытия (защищённая тройка, §151) в тонком слое: по положению метки в окне —
q = Q/r² (Q = Σ cp² — квадрат «радиуса» метки в окне; край окна q → 1, вес окна w = (r² − Q)² → 0) — и по тонкому радиусу |y|². Сравнение: все метки поровну (равномерно)
и все моды сектора (среднее по спектру — тоже равномерно). Если нули сидят у q → 1, лёгкие поколения — краевые состояния окна (как поверхность топологического изолятора)."""
import os, sys, math, time, numpy as np, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
exec(open(os.path.join(_D, 'vac3_31.py'), encoding='utf-8').read().split("E0, m0 = evalE")[0])
Qn = (cp[I] ** 2).sum(1) / r ** 2; y2 = (Y ** 2).sum(1); wn = w / w.max()
edges = np.array([0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0])
def spec_j(kk):
    s_ = [j for j in range(3) if kk[j] in (3, 5)]; return s_[0] if len(s_) == 1 else -1
def prof(p):
    p = p / p.sum(); h = np.array([p[(Qn >= a) & (Qn < b)].sum() for a, b in zip(edges[:-1], edges[1:])])
    return h, (p * Qn).sum(), (p * wn).sum(), (p * y2).sum()
hu, qu, wu, yu = prof(np.ones(n))
print('меток %d; равномерно: доли по слоям окна q = Q/r² %s; ⟨q⟩ = %.3f, ⟨w/w_max⟩ = %.3f, ⟨|y|²⟩ = %.3f'
      % (n, ' '.join('%.3f' % x for x in hu), qu, wu, yu), flush=True)
for rho, Mo in [tuple(float(v) for v in x.split(':')) for x in os.environ.get('PTS', '0.2:11.466,0:12.0,0:5.0').split(',')]:
    eps = 0.01 + rho * np.array([1, 1, -2]) / math.sqrt(6); P = {0: np.zeros(n), 1: np.zeros(n), 2: np.zeros(n), -1: np.zeros(n)}; cnt = {0: 0, 1: 0, 2: 0, -1: 0}
    for kk, (h0, g7, _) in blk.items():
        Hs = h0 - Mo * g7 - sum(e_ * Pb for e_, Pb in zip(eps, blkP[kk])); Hs = (Hs + Hs.conj().T) / 2
        e, U = la.eigh(Hs); Dv = np.eye(len(e)) + g7 @ ((U * np.sign(e)) @ U.conj().T)
        _, sv, Wh = la.svd(Dv); Z = Wh[sv < 1e-9].conj().T
        if Z.shape[1] == 0: continue
        V = Bs[kk] @ Z; j = spec_j(kk); P[j] += (np.abs(V) ** 2).reshape(n, d, -1).sum((1, 2)); cnt[j] += Z.shape[1]
    for j in (0, 1, 2, -1):
        if cnt[j] == 0: continue
        h, q, w_, y_ = prof(P[j])
        print('ρ = %.2f, M = %.3f, %s (нулей %d): доли по слоям q %s; ⟨q⟩ = %.3f (равн. %.3f), ⟨w/w_max⟩ = %.3f (равн. %.3f), ⟨|y|²⟩ = %.3f (равн. %.3f)'
              % (rho, Mo, ('вид %d' % j) if j >= 0 else 'прочие', cnt[j], ' '.join('%.3f' % x for x in h), q, qu, w_, wu, y_, yu), flush=True)
# стена — где локальная масса Вильсона W(метка) (коэффициент при Γ₇ на диагонали H₀) равна M: вес окна w → 0 у края ⇒ W растёт к краю
Hc = H0.tocsr(); g7d = G7[:d, :d].toarray()
Wl = np.array([np.real(np.trace(g7d @ Hc[i*d:(i+1)*d, i*d:(i+1)*d].toarray())) / d for i in range(n)])
for a, b in zip(edges[:-1], edges[1:]):
    s_ = (Qn >= a) & (Qn < b)
    if s_.any(): print('  слой q %.1f–%.1f: меток %4d, локальная масса Вильсона W: медиана %.2f (мин %.2f, макс %.2f)' % (a, b, s_.sum(), np.median(Wl[s_]), Wl[s_].min(), Wl[s_].max()), flush=True)
s_ = np.abs(Wl - 12.0) < 1.0
print('метки с |W − 12| < 1: %d; доли по слоям q: %s' % (s_.sum(), ' '.join('%.2f' % (((Qn >= a) & (Qn < b) & s_).sum() / max(s_.sum(), 1)) for a, b in zip(edges[:-1], edges[1:]))), flush=True)
print('К7с-итог. готово   %.0f с' % (time.time() - T0))

"""§463 (поправка §466): срез 1+1 из ядра (`world/mir.py`) — что выходит само. Цепочка — правило окна с точным τ (200 событий), оператор порядка, море — знак спектра.
(а) свет: без массы пакет идёт со скоростью 1; (б) масса — щель при β·θ на событиях глубины ≥ k: лестница ×τ;
(в) разрыв струны: два заряда ±g на расстоянии D, поле — счёт (½·g·|x − x₀|); море собирает заряд у источников, как только g·D > 2m."""
import os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from goldlab.world import mir
x, s, r = mir.chain(); n = len(x); k = mir.depth(s, r); X = np.kron(x, [1, 1])
# (а) свет
e, W = mir.bands(mir.operator(x, None)); g = np.exp(-(x - 60) ** 2 / 200 + 0.5j * (x - 60)); P = W[:, e > 0]
psi = P @ (P.conj().T @ np.kron(g, [1, 0])); psi /= np.linalg.norm(psi); x0 = np.real(np.vdot(psi, X * psi)); p = mir.evolve(psi, e, W, 60)
print('(а) свет: пакет прошёл %.2f за 60 (скорость %.4f)' % (np.real(np.vdot(p, X * p)) - x0, (np.real(np.vdot(p, X * p)) - x0) / 60))
# (б) масса и лестница
TH = 0.5; gaps = []
for kk in range(1, 6):
    e, _ = mir.bands(mir.operator(x, np.where(k >= kk, TH, 0.0))); gaps.append(np.abs(e).min())
print('(б) масса (β·θ = %.1f на глубине ≥ k): ' % TH + ', '.join('k=%d: %.4f (θ·τ⁻ᵏ = %.4f)' % (i + 1, v, TH * mir.core.TAU ** -(i + 1)) for i, v in enumerate(gaps))
      + '; ступени ' + ' '.join('×%.3f' % (gaps[i] / gaps[i + 1]) for i in range(len(gaps) - 1)))
# (в) разрыв струны: море — все состояния ниже щели; заряд, собранный на половине цепочки у +g
H0 = mir.operator(x, np.where(k >= 1, TH, 0.0)); m0 = np.abs(np.linalg.eigvalsh(H0)).min(); D = 60; X1, X2 = x.mean() - D / 2, x.mean() + D / 2; half = x < x.mean()
def charge(V):
    e, Wv = np.linalg.eigh(H0 + np.diag(np.kron(V, [1, 1]))); occ = Wv[:, :n]; return (np.abs(occ) ** 2).reshape(n, 2, -1).sum((1, 2))
q0 = charge(np.zeros(n)); print('(в) разрыв струны (щель m = %.3f; заряды ±g на расстоянии %d; порог g·D = 2m):' % (m0, D))
for gg in (0.004, 0.008, 0.012, 0.016, 0.024):
    dq = charge(0.5 * gg * (np.abs(x - X1) - np.abs(x - X2))) - q0
    print('   g = %.3f (g·D = %.2f, 2m = %.2f): заряд моря на половине у +g %+.3f' % (gg, gg * D, 2 * m0, dq[half].sum()), flush=True)
print('мир из ядра: готово')

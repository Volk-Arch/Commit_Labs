"""§463: мир из 50 строк (`world/mir.py`) — что из него выходит само, без единого правила руками. Срез 1+1 на кольце (89/55, 199 событий, ρ = 1).
(а) свет: без поворотов пакет идёт ровно со скоростью 1; (б) масса — щель квазиэнергий при повороте на событиях глубины ≥ k: m ≈ θ·τ⁻ᵏ, лестница ×τ;
(в) разрыв струны: поле двух зарядов ±g — счёт событий источников в прошлом конусе; когда энергия поля между ними (g·D) превышает 2m, вакуум мира содержит пару, закрывающую заряды."""
import os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from goldlab.world import mir
x, s, r, L = mir.chain(); n = len(x); k = mir.depth(s, r); j = np.arange(n)
# (а) свет
psi = np.zeros((2, n), complex); psi[0] = np.exp(-(j - 40) ** 2 / 50); psi /= np.linalg.norm(psi); zero = np.zeros(n)
for t in range(60): psi = mir.step(psi, zero)
pr = (np.abs(psi) ** 2).sum(0); print('(а) свет: пакет прошёл %.2f места за 60 шагов (скорость %.3f)' % ((pr * j).sum() - 40, ((pr * j).sum() - 40) / 60))
# (б) масса и лестница
TH = 0.5; gaps = []
for kk in range(1, 5):
    E, V, _ = mir.sea(np.where(k >= kk, TH, 0.0)); gaps.append(np.abs(E).min())
print('(б) масса (θ = %.1f на глубине ≥ k): ' % TH + ', '.join('k=%d: %.4f (θ·τ⁻ᵏ = %.4f)' % (i + 1, g, TH * mir.TAU ** -(i + 1)) for i, g in enumerate(gaps)) + '; ступени ' + ' '.join('×%.3f' % (gaps[i] / gaps[i + 1]) for i in range(3)))
# (в) разрыв струны: два заряда ±g на расстоянии D, поле между ними — счёт событий источников (установившаяся часть: V_j = ½·Σ g·(−|j − j₀|));
#     вакуум — море оператора порядка на той же цепочке (world.threads.order_op: синк-производная по счёту, масса — θ на глубоких) с этим полем.
#     Заряд, который море собирает у источников: 0 — струна цела; ≈ ∓1 — из моря вышла пара и закрыла заряды (порог g·D ≈ 2m)
from goldlab.world.threads import order_op
xs = x[:, None]; mass = np.where(k >= 1, TH, 0.0); H0 = order_op(xs, [0], mass).toarray()
e0 = np.linalg.eigvalsh(H0); m0 = np.abs(e0).min(); D = 60; j1, j2 = n // 2 - D // 2, n // 2 + D // 2
def charge(V):
    e, W = np.linalg.eigh(H0 + np.kron(np.diag(V), np.eye(2))); occ = W[:, e < 0]; return (np.abs(occ) ** 2).reshape(n, 2, -1).sum((1, 2))
q0 = charge(np.zeros(n)); print('(в) разрыв струны (оператор порядка, щель m = %.3f; заряды ±g на расстоянии %d; порог g·D = 2m):' % (m0, D))
for g in (0.004, 0.008, 0.012, 0.016, 0.024, 0.04):
    V = 0.5 * g * (np.abs(j - j1) - np.abs(j - j2)); dq = charge(V) - q0; half = j < n // 2
    print('   g = %.3f (g·D = %.2f, 2m = %.2f): заряд моря на половине у +g %+.3f, у −g %+.3f' % (g, g * D, 2 * m0, dq[half].sum(), dq[~half].sum()), flush=True)
print('мир из 50 строк: готово')

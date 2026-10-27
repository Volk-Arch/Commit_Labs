"""Д1.2 (журнал `track31-doc` §195): правило толщины слоя из порядка — по рецепту 1+1. Постановка §35 (срез 3+1 из порядка, ρ = 1, R = 7.5; двудольный оператор узел среза ↔ событие слоя,
ориентированная связь W = узел − место события). §35: ближайший слой — удвоители тяжёлые; толстый (T = 3) — плоские: толщина — выбор. Здесь пара «узел — событие» не «есть/нет», а с весом самой
частицы — пропагатором 1+1 «одного правила» J0(mτ) (канон 08: Σ J0(mτ) по сравнимым парам = A_d(□ + m²)^{−d/2} в любой размерности), τ — собственное время пары.
Критерий: (1) масса² углов (удвоителей) и скорость у угла; (2) **не зависит от толщины** (слои T = 1.5 и 3) — тогда правило найдено. Прибор — тот же, что раздел 7 `doublers31`."""
import os, sys, math, time, numpy as np
from scipy.special import j0
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.instruments31 import slice_build, count_sites
T0 = time.time()
B = slice_build(1.0, 12.0, 7.5, 3.0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'work', 'doublers', 'slice_r1_h12_R75.npz'))
site, a = count_sites(B); nn = len(site); XA = np.array(B['XA'])
print('узлов %d, ā = %.3f   %.0f с' % (nn, a, time.time() - T0), flush=True)
Bx = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'work', 'doublers', 'slice_r1_h12_R75_FP3.npz'))
sig = [np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.array([[1, 0], [0, -1]], complex)]
sw = 4.0; cents = [np.zeros(3)] + [2.0 * v for v in np.r_[np.eye(3), -np.eye(3)]]
def ray(ops, p, c0):
    gg = np.exp(-((site - c0) ** 2).sum(1) / (2 * sw ** 2)); v = gg * np.exp(1j * site @ p); u = [O.T @ v for O in ops]
    A = sum(sig[i] @ sig[j] * (np.conj(u[i]) @ u[j]) for i in range(3) for j in range(3)) / (np.conj(v) @ v); return np.linalg.eigvalsh(0.5 * (A + A.conj().T))[0]
for key in ('F_1.5', 'F_3.0'):
    F = np.array(Bx[key], float); XF = np.array(Bx['X' + key]); rows, cols = np.nonzero(F)
    dX = XF[cols] - XA[rows]; tau2 = dX[:, 0] ** 2 - (dX[:, 1:] ** 2).sum(1); tau = np.sqrt(np.maximum(tau2, 0))
    print('%s: пар %d, на узел %.1f, τ от %.2f до %.2f (медиана %.2f)' % (key, len(rows), len(rows) / nn, tau.min(), tau.max(), np.median(tau)), flush=True)
    for m in [None] + [float(x) for x in os.environ.get('MS', '1,2,3,5').split(',')]:
        w = np.ones(len(rows)) if m is None else j0(m * tau)
        Fw = np.zeros(F.shape); Fw[rows, cols] = w; deg = np.abs(Fw).sum(0); ev = np.nonzero(deg > 1e-12)[0]
        xe = (np.abs(Fw[:, ev]).T @ site) / deg[ev][:, None]; xm = np.zeros((F.shape[1], 3)); xm[ev] = xe
        Wv = site[rows] - xm[cols]; G = [np.zeros(F.shape) for _ in range(3)]
        for i in range(3): G[i][rows, cols] = w * Wv[:, i]
        e = lambda p: np.mean([ray(G, np.asarray(p, float), c0) for c0 in cents]); e0 = e((0, 0, 0)); c = (e((0.4, 0, 0)) - e0) / 0.16
        ec = e((math.pi, 0, 0)); ec2 = e((math.pi, math.pi, 0)); vel = (e((math.pi - 0.4, 0, 0)) - ec) / 0.16 / c
        print('   вес %s: масса² угла (π,0,0) %.3f, (π,π,0) %.3f; скорость² у угла %.3f; знак c %+.0f   %.0f с' % ('1 (как §35)' if m is None else 'J0(%gτ)' % m, (ec - e0) / c, (ec2 - e0) / c, vel, np.sign(c), time.time() - T0), flush=True)
print('Д1.2: готово   %.0f с' % (time.time() - T0))

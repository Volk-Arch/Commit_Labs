"""Как смотреть правильно: локальный оператор среза — общее НЕПОСРЕДСТВЕННОЕ следующее событие (связь вверх от обоих) против толстого слоя T = 3."""
import sys, math, time, numpy as np; sys.path[:0] = ['/home/claude/goldlab/goldlab/scripts', '/home/claude/goldlab']
import slice3 as S3
from goldlab import worlds as Wd
rho, h, R, Tl = 1.0, 12.0, 9.0, float(sys.argv[1]) if len(sys.argv) > 1 else 2.0; T0 = time.time()
X = Wd.gold31(rho, 'diamond', H=2 * h).X; X = X[np.argsort(X[:, 0], kind='stable')]; n = len(X)
P, F = S3.world_counts(X); d = round(S3.mm_dim_from(P, n))
tb2 = (2 * h) ** 2 * ((P + 0.5) / n) ** (2 / d); tt2 = (2 * h) ** 2 * ((F + 0.5) / n) ** (2 / d); th = (tb2 - tt2) / (4 * h); rh = np.sqrt(np.maximum((th + h) ** 2 - tb2, 0))
cand = np.nonzero((np.abs(th) < 1.5) & (rh < R + 2))[0]; cand = cand[np.argsort(np.abs(th[cand]))]
Cc = S3.rel_rows(X, cand, cand); rel = Cc | Cc.T; bl = np.zeros(len(cand), bool); ch = []
for i in range(len(cand)):
    if not bl[i]: ch.append(i); bl |= rel[i]; bl[i] = True
A = cand[np.array(ch)]; A = A[rh[A] < R]; nA = len(A); del Cc, rel
slab = np.nonzero((th > 0) & (th <= Tl) & (rh < R + Tl + 0.5))[0]; ns = len(slab)
Fa = S3.rel_rows(X, A, slab).astype(np.float32); Css = S3.rel_rows(X, slab, slab).astype(np.float32)
Nmid = Fa @ Css                                  # число событий слоя строго между a и z
Lk = (Fa > 0) & (Nmid == 0)                      # связь: a ⋖ z
print('мир %d, срез %d, тонкий слой T = %g: %d событий; связей вверх на событие среза %.2f   %.0f с' % (n, nA, Tl, ns, Lk.sum(1).mean(), time.time() - T0), flush=True)
L = Lk.astype(np.float64); Q = L @ L.T; deg = Q.sum(1); Dm = 1 / np.sqrt(np.maximum(deg, 1e-9))
mu, V = np.linalg.eigh(Dm[:, None] * Q * Dm[None, :])
order = np.argsort(-mu); rho_s = nA / (4 * math.pi * R ** 3 / 3); Vs = nA / rho_s
kr = np.empty(nA); kr[order] = (6 * math.pi ** 2 * np.arange(nA) / Vs) ** (1 / 3)        # k по номеру (закон Вейля)
# альтернатива: квадратичная калибровка 1 − μ = c₂k² по нижним модам (n = 10…60)
lo = order[10:60]; c2 = np.median((1 - mu[lo]) / kr[lo] ** 2); kq = np.sqrt(np.maximum(1 - mu, 0) / c2)
r = np.linalg.norm(X[A, 1:] - X[A[np.argmax((P + F)[A])], 1:], axis=1)
def test(kk, K, tag):
    inb = kk <= K; Vb = V[:, inb]; kb = kk[inb]; row = []
    for w in (0.8, 1.2, 1.6, 2.4, 3.2):
        f = np.exp(-r ** 2 / (2 * w * w)); c = Vb.T @ f; k2 = (c ** 2 * kb ** 2).sum() / (c @ c)
        q = np.linspace(0, K, 4000); pk = q ** 2 * np.exp(-q * q * w * w); k2c = np.trapezoid(pk * q * q, q) / np.trapezoid(pk, q)
        row.append('w=%.1f: %.3f/%.3f (%.2f)' % (w, k2, k2c, (c @ c) / (f @ f)))
    print('  %s, полоса K ≤ %.1f: ' % (tag, K) + '; '.join(row), flush=True)
Kg = [0.5, 1, 1.5, 2, 2.5, 3]
print('  Вейль для k по квадратичной калибровке: %s' % ' '.join('K=%.1f: %.2f' % (K, (kq < K).sum() / (Vs * K ** 3 / (6 * math.pi ** 2))) for K in Kg), flush=True)
for K in (1.8, 2.5, 3.0):
    test(kr, K, 'k по номеру'); test(kq, K, 'k квадратично (c₂ по нижним модам)')

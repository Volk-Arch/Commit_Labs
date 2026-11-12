"""Стационарен ли сигнал? Частота уровня по окнам времени на мире H = 36 (канон density31), при фиксированной вставке E и при U + δU."""
import sys, os, math, time, numpy as np
sys.path.insert(0, '/home/claude/goldlab')
from goldlab import atom31f as Af, rules31 as Ru, hinv as Hv
TAU = (1 + 5 ** 0.5) / 2; M = float(os.environ.get('MW', 1 / TAU ** 2)); Af.AL = 0.6; Af.A = 0.5; H = 36.0; R = 7.5
W, obs = Ru.observed_world(M, 0.6, R, rho=1.0, H=H, Hbig=76.0); W.order_setup(0.6, r_n=float(os.environ.get('RN','1.0'))); U = W.U_order; print('ядро: событий', W.nuc.sum(), flush=True); U = (-float(os.environ.get('SA','0.6')) / np.sqrt(np.linalg.norm(W.X[:, 1:], axis=1) ** 2 + float(os.environ.get('SAA','0.5'))**2)) if os.environ.get('SMOOTH') else U; X = W.X; t = X[:, 0]; r = np.linalg.norm(X[:, 1:], axis=1)
print('U·r по времени (r 3–5):', ' '.join('t%.0f:%.3f' % (a, np.mean((U * r)[(r > 3) & (r < 5) & (t > a) & (t < a + 4)])) for a in range(0, 36, 4)), flush=True)
def chans(phi, t1, t2, dtb=0.5, nsh=6):
    shells = np.linspace(0, R, nsh + 1); sh = np.digitize(r, shells) - 1; ed = np.arange(t1, t2 + 1e-9, dtb); kb = np.digitize(t, ed) - 1; Y = []
    for c in range(nsh):
        ok = (sh == c) & (kb >= 0) & (kb < len(ed) - 1); cnt = np.bincount(kb[ok], minlength=len(ed) - 1)
        Y.append((np.bincount(kb[ok], phi[ok].real, len(ed) - 1) + 1j * np.bincount(kb[ok], phi[ok].imag, len(ed) - 1)) / np.maximum(cnt, 1) * (shells[c + 1] ** 3 - shells[c] ** 3))
    return np.array(Y), dtb
for E, dU in [(float(os.environ.get('E0W','0.314'))+d, d) for d in (0.0, -0.1, -0.04)]:
    phi = W.run(-(2 * E * (U + dU) - (U + dU) ** 2), f=W.f_order); out = []
    for t1, t2 in ((1.5, 20), (8, 27), (16, 35.5), (1.5, 35.5)):
        Y, dtb = chans(phi, t1, t2); lv = Hv.level(Y, dtb, 0.05, M)[0]; out.append('[%g,%g]: %.4f' % (t1, t2, lv))
    amp = [np.abs(phi[(t > a) & (t < a + 4) & (r < 5)]).mean() for a in range(0, 36, 8)]
    print('E=%.3f δU=%+.2f: %s | |φ| по времени: %s' % (E, dU, '  '.join(out), ' '.join('%.3g' % v for v in amp)), flush=True)

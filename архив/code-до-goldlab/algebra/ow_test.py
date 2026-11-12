import os, sys, numpy as np
src=open('crystal_ci3.py').read().split("NP = int(os.environ.get('NPER'")[0]; exec(src)
import orb_whole as OW
Uf, Uev, F = field([0.0], 0.2); K, _ = Fe.dirac_component_K(w, Uf, m); K0, _ = Fe.dirac_component_K(w, Uf, 0.0)
g_ = lambda s_: np.exp(-s_ * s_ / 2); f_ = np.where(src, g_(x), 0); p_ = K.T @ f_; lt = K0.T @ f_
omS = np.linspace(-3.2, 3.2, 6401); S = Ob.spectrum(t[sel], g_(x[sel]) * p_[sel], omS); S /= S.max()
pk = [e for e, h in Ob.peaks(omS, S, 0.1) if abs(e) > 0.3]; print('пики', np.round(pk, 3))
for t0 in (1.5, 4, 7, 10):
    for xm in (4.0, 8.0):
        xs, ch = OW.channels(t, x, [p_], ts + t0, L - 4, xm, [lt]); om, amps, rel = OW.fit(ch, sorted([-e for e in pk]))
        print('окно с ts+%g, |x|<%g: каналов %d, невязка %.3f, частоты %s' % (t0, xm, len(ch), rel, np.round(-np.sort(om), 4)), flush=True)
print('--- спектр, суммированный по всем каналам x (без весовой огибающей) ---')
xs, ch = OW.channels(t, x, [p_], ts + 4, L - 4, 8.0, [lt])
Ssum = np.zeros(len(omS))
for tt, y, j, k, l_ in ch:
    if len(tt) < 8: continue
    A = np.c_[np.ones_like(tt), tt, l_]; c, *_ = np.linalg.lstsq(A, y, rcond=None); yr = y - A @ c     # убрать медленное и свет
    Ssum += Ob.spectrum(tt, yr, omS)
Ssum /= Ssum.max(); pk2 = Ob.peaks(omS, Ssum, 0.02); print(sorted([(round(a, 3), round(b, 3)) for a, b in pk2], key=lambda z: -z[1])[:16])
om0 = sorted([-a for a, b in pk2 if abs(a) > 0.3])
om, amps, rel = OW.fit(ch, om0); print('мод %d, невязка %.3f; уровни (частица, e^{+iEt}): %s' % (len(om), rel, np.round(sorted([-o for o in om if -o > 0]), 4)))

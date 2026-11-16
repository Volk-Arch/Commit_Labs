"""Цена кривизны вакуумом на нашем мире: конус из k четвертей кристалла (instruments/cone.py), вакуум среза ½Σ√(k² + m²), 1/G из половины разности k = 3 и 5 (журнал §537).
Запуск: python cone31.py (TT = толщина слоя оператора среза; KS = 4,3,5; RR = 9; HH = 12)."""
import sys, os, math, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from goldlab.instruments import cone as C
from goldlab.world.slice import slice_build
rho, h, R, T = 1.0, float(os.environ.get('HH', '12')), float(os.environ.get('RR', '9')), float(os.environ.get('TT', '3'))
MS = [0.0, 0.05, 0.5, 1, 1.5, 2, 3, 4, 6, 10]; out = {}; T0 = time.time()
for k in [int(v) for v in os.environ.get('KS', '4,3,5').split(',')]:
    W = C.cone_world(k, rho, h); B = C.cone_slice(W, R, T, rho); B['dh'] = float('nan')
    E = C.vacuum(B, MS); out[k] = dict(n=len(W), nA=B['nA'], E=E, kk=np.asarray(B['kk']), rA=np.asarray(B['rA']), lamQ=np.asarray(B['lamQ']))
    print('k = %d: событий %d, на срезе %d, E(m=0) = %.4f, d̂ = %.3f   %.0f с' % (k, len(W), B['nA'], E[0], B['dh'], time.time() - T0), flush=True)
    np.savez(os.environ.get('OUT', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'work', 'cone_%d.npz')) % k, **out[k])
if all(k in out for k in (3, 4, 5)):
    for k in (3, 5): print('k = %d: срез / (k/4)·срез₄ = %.4f' % (k, out[k]['nA'] / (k / 4 * out[4]['nA'])))
    Lz = 2 * R
    for i, m in enumerate(MS):
        d3 = out[3]['E'][i] - 0.75 * out[4]['E'][i]; d5 = out[5]['E'][i] - 1.25 * out[4]['E'][i]; lin = -(d3 - d5) / math.pi / Lz
        print('m = %5.2f: ΔE₃ = %+.4f, ΔE₅ = %+.4f; 1/(8πG) на длину оси = %+.5f ⇒ 1/G = %+.4f' % (m, d3, d5, lin, 8 * math.pi * lin), flush=True)

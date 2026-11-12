import sys, os, math, time, numpy as np
sys.path.insert(0, '/home/claude/goldlab')
from goldlab import atom31f as Af, rules31 as Ru, hinv as Hv
TAU = (1 + 5 ** 0.5) / 2; M = 1 / TAU ** 2; Af.AL = 0.6; Af.A = 0.5
rho = float(os.environ.get('RHO', '2')); R = 7.5; H = 20.0
W, obs = Ru.observed_world(M, 0.6, R, rho=rho, H=H); U = W.U_order
def modes(E, Uv):
    phi = W.run(-(2 * E * Uv - Uv * Uv), f=W.f_order); Y, dtb = Af.shell_channels(W.at, phi); om, ga, w = Hv.pencil(Y, dtb, 8)
    return ' '.join('(%.4f,%.3f,%.2f)' % (a, b, c / w[0]) for a, b, c in zip(om, ga, w) if 0 < a < 1.2)
for E, dU in ((0.3007, 0), (0.2507, -0.05), (0.2007, -0.1), (0.2507, 0), (0.3007, -0.05)):
    print('E=%.4f δU=%+.2f: %s' % (E, dU, modes(E, U + dU)), flush=True)

#!/usr/bin/env python3
"""Скан начальных данных уравнений среза (A, A', B' при r0) — ищем решения с q = p_t/p_r → 0 (плоские кривые)."""
import numpy as np, sys, math
sys.path.insert(0, '/home/claude/code')
from rt_ode import geom, step_acc, schw
def run(M, w, r0, r1, dA, dAp, dB, n):
    A, Ap, Bp, App, Bpp = schw(r0, M, w); s = np.array([A * (1 + dA), Ap * (1 + dAp), Bp * (1 + dB)]); g = np.array([App, Bpp])
    rs = np.geomspace(r0, r1, n); out = []
    for i in range(n - 1):
        r, hh = rs[i], rs[i + 1] - rs[i]
        def D(rr, ss):
            nonlocal g
            acc, e = step_acc(rr, ss, w, g); g = acc; return np.array([ss[1], acc[0], acc[1]]), e
        try:
            k1, e = D(r, s); k2, _ = D(r + hh / 2, s + hh / 2 * k1); k3, _ = D(r + hh / 2, s + hh / 2 * k2); k4, _ = D(r + hh, s + hh * k3)
        except Exception: break
        if e > 1e-3 or not np.all(np.isfinite(k4)): break
        s = s + hh / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        _, (eps, pr, pt, f, h, fp) = geom(rs[i + 1], *s, *g, w)
        if f <= 0: break
        out.append((rs[i + 1], f, h, rs[i + 1] * fp / (2 * f), pt / pr if pr else np.nan, s[2], eps, pr))
    return np.array(out)
if __name__ == '__main__':
    M, w = 1.0, float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    for dA, dAp, dB in [(0, 0, 0), (0.02, 0, 0), (0, 0.2, 0), (0, -0.2, 0), (0, 0, 0.2), (0, 0, -0.2), (0, 0, 0.5), (0.02, 0.5, 0), (0, 0, 1.0)]:
        o = run(M, w, 10.0, 3000.0, dA, dAp, dB, 600)
        if len(o) < 5: print(f'δ = {dA},{dAp},{dB}: сразу рвётся'); continue
        r = o[:, 0]; ex = o[:, 3] * r - M
        sel = [i for i in np.searchsorted(r, [20, 100, 500, 2000]) if i < len(r)]
        q = ' '.join(f'{o[i, 4]:+.3f}' for i in sel); bp = ' '.join(f'{o[i, 5]:.3f}' for i in sel); mx = ' '.join(f'{ex[i]:+.3f}' for i in sel)
        print(f'δ(A,A′,B′) = ({dA:+.2f},{dAp:+.2f},{dB:+.2f}): до r = {r[-1]:.0f}; r=20/100/500/2000: q = {q}; B′ = {bp}; M_доп = {mx}')

#!/usr/bin/env python3
"""МАССА = ФАЗА ЗА ШАГ (как в dirac.py: m ≈ 0.63·atan ε — там фаза шла на звено). Число звеньев вдоль цепочки — это и есть
собственное время (время из порядка), поэтому фаза e^{−iθ} за каждый шаг — лоренц-инвариантные часы. Но у разных путей
к одной точке разное число шагов ⇒ фаза влияет и на движение: пути с числом шагов около максимального (самая длинная
цепочка = геодезическая) складываются, остальные гасятся. Вопрос: одно ли это число — часы и «тяжесть»?
Тест — широкий пакет покоя (k ≈ 0): частота фазы в центре и доля, оставшаяся в центре, против θ; плюс точечный источник."""
import sys, math, numpy as np
_a = sys.argv; sys.argv = sys.argv[:1]
import chiral as CH
from interact import Rule
sys.argv = _a
def packet(W, t0=-12.0, half=4.0):
    X = W.X; ev = [k for k in range(W.n) if abs(X[k, 0] - t0) < 0.45 and abs(X[k, 1]) < half]
    inj = {k: [e for e in W.eout[k] if abs(W.rap[e]) < 1e-9] for k in ev}
    amp = np.zeros(W.E, complex)
    for k in W.order:
        li, lo, V = W.legs[k]; vin = amp[li]
        vout = V @ vin if len(li) and len(lo) else np.zeros(len(lo), complex); amp[lo] = vout * W.leg[lo]
        for e in inj.get(k, []): amp[e] += W.leg[e]
    rows = []
    for dt in np.arange(1.0, 15.0, 1.0):
        t = t0 + dt; cr = (X[W.I, 0] < t) & (X[W.J, 0] >= t)
        xm = X[W.I, 1] + (X[W.J, 1] - X[W.I, 1]) * (t - X[W.I, 0]) / (X[W.J, 0] - X[W.I, 0]); p = np.abs(amp[cr]) ** 2
        c = np.abs(xm[cr]) < half - 1; rows.append((dt, p[c].sum() / p.sum(), amp[cr][c].sum()))
    ts = np.array([r[0] for r in rows]); A = np.array([r[2] for r in rows]); ph = np.unwrap(np.angle(A))
    return [r[1] for r in rows], abs(np.polyfit(ts[2:], ph[2:], 1)[0]), np.abs(A)
w = CH.sym_world(4.0, 24.0); X = w.X
for kern, m0 in (('излом', 0.3), ('излом', 0.1)):
    print(f'ядро {kern}, m₀ = {m0}:')
    for th in (0.0, 0.2, 0.5, 1.0, 1.5):
        W = Rule(X, m0, 0.0, hop=th)
        frac, freq, A = packet(W)
        print(f'   θ = {th}: доля в центре Δt 2/6/10/14: {frac[1]:.2f} {frac[5]:.2f} {frac[9]:.2f} {frac[13]:.2f}; частота фазы центра {freq:.3f}; |A| {" ".join(f"{a:.2f}" for a in A[::3])}')
        sys.stdout.flush()

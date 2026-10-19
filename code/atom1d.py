#!/usr/bin/env python3
"""«АТОМ» 1+1: квант в поле разноимённого неподвижного заряда (тяжёлое ядро) на золотом кристалле.
Поле ядра собрано по кристаллу (`chargeforce.field`), калибровка — без чистой калибровочной части (A⁰ ≈ 0 у старта).
В 1+1 кулоновский потенциал линейный: V = F|x|, F = |qQ|·E. Классически частица, отпущенная на расстоянии d, падает
на ядро, проскакивает его и возвращается — колебание с периодом 4t*, t* = √((m + Fd)² − m²)/F. Ждём: при разноимённых
зарядах центр пакета переходит через ядро на другую сторону и разворачивается (связанное состояние); при одноимённых —
уходит; без заряда — стоит."""
import os, sys, math, numpy as np
os.environ.setdefault('LW', '20')
import chargeforce as CF
t, x = CF.t, CF.x
Xc, d, t0 = 0.0, 1.5, -9.0
steps = np.arange(1.0, 17.5, 1.0)
A0, _ = CF.field(Xc, 1.0)
S = (np.abs(x - d) < 1.5) & (t > t0 - 1) & (t < t0 + 17)
c = np.linalg.lstsq(np.c_[t[S], np.abs(x[S] - Xc), np.ones(S.sum())], A0[S], rcond=None)[0]
E = -c[1]; A = A0 - c[0] * t; A -= A[(np.abs(t - t0) < 0.45) & (np.abs(x - d) < 1)].mean()
print(f'ромб {CF.Lw}: событий {CF.n}; поле ядра на кристалле E = {E:.3f}; пакет на расстоянии d = {d}, m = {CF.m}')
def run(q):
    psi = CF.packet(A, q, d, t0)
    rows = []
    for s in steps:
        Sl = np.abs(t - (t0 + s)) < 0.5; p = np.abs(psi[Sl]) ** 2; p /= p.sum()
        rows.append(((p * x[Sl]).sum(), (p * np.abs(x[Sl])).sum(), p[np.abs(x[Sl]) < 4].sum()))
    return np.array(rows)
def classical(F, m=1.0):
    ts = math.sqrt((m + F * d) ** 2 - m * m) / F; out = []
    for s in steps:
        ph = s % (4 * ts); u = ph % (2 * ts)
        y = d - (math.sqrt(m * m + F * F * min(u, 2 * ts - u) ** 2) - m) / F       # расстояние вдоль полупериода
        out.append(y if ph < 2 * ts and u <= ts else (y if ph < 2 * ts else y))
    # построим явно: 0..t*: x = d − Δ(t); t*..3t*: x = −(d − Δ(|t − 2t*|)); 3t*..4t*: снова +
    xs = []
    for s in steps:
        ph = s % (4 * ts)
        if ph <= ts: xs.append(d - (math.sqrt(m * m + F * F * ph * ph) - m) / F)
        elif ph <= 3 * ts: v = abs(ph - 2 * ts); xs.append(-(d - (math.sqrt(m * m + F * F * v * v) - m) / F))
        else: v = 4 * ts - ph; xs.append(d - (math.sqrt(m * m + F * F * v * v) - m) / F)
    return np.array(xs), ts
res = {q: run(q) for q in (-0.5, 0.0, 0.5)}
cl, ts = classical(0.5 * E)
print(f'классика (разноимённые): период 4t* = {4 * ts:.1f}; t − t₀ = ' + ' '.join(f'{s:4.0f}' for s in steps))
print('   классика ⟨x⟩      ' + ' '.join(f'{v:+5.2f}' for v in cl))
for q, lab in ((-0.5, 'разноимённые (q = −0.5)'), (0.0, 'без заряда'), (0.5, 'одноимённые (q = +0.5)')):
    r = res[q]
    print(f'{lab}:\n   центр ⟨x⟩        ' + ' '.join(f'{v:+5.2f}' for v in r[:, 0]) + '\n   ⟨|x|⟩            ' + ' '.join(f'{v:5.2f}' for v in r[:, 1]) + '\n   P(|x| < 4)       ' + ' '.join(f'{v:5.2f}' for v in r[:, 2]))
np.save('/tmp/claude-0/-home-claude/8f20417e-eecf-5054-8071-09c440210416/scratchpad/atom1d.npy', np.array([res[q] for q in (-0.5, 0.0, 0.5)]))

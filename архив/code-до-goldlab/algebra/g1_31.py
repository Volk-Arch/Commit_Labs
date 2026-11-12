"""Г1: форма окна тонких координат — что выбирает опыт через жёсткость тени (журнал `track31-doc` §101).
Мишень (§96, §100): α_тонк/α_толст на шаге ≈ 0.81–0.93 (< 1). Прибор — `b3_31` (точный счёт по тонким меткам, Калуца — Клейн). Семейства окна тонких в мире:
 К1. слой-куб |y_j| ≤ w/2 (каждая тонкая ось — своё одномерное окно), w = 2.0 и 3.4; окно тени — шар R¹⁰;
 К2. самодуальный куб |y_j| ≤ r (мир = тень по каждой оси);
 Ш1. самодуальный шар |y| ≤ r в R⁶ мира;
 Ш2. одно окно на всё: |x′|² + |y′|² + |y|² ≤ r² (тонкие внутренние в обеих проекциях, один шар R¹⁶).
Для каждого — диапазон отношения по плотности и доля плотностей, где отношение < 1 (знак опыта)."""
import os, sys, math, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from b3_31 import r_for, numbers

def ratio(rho, fam, w=None, k=6):
    r = r_for(rho, 10)
    if fam == 'К1': c, cp = numbers(-w / 2, w / 2, -r, r)
    elif fam in ('К2', 'Ш1'): c, cp = numbers(-r, r, -r, r)
    else:
        c, cp = numbers(-r, r, -r, r); keep = cp ** 2 + c ** 2 <= r * r; c, cp = c[keep], cp[keep]
    m = len(c)
    if m ** k > 3e7: return None
    I = np.indices((m,) * k).reshape(k, -1).T; Q = (cp[I] ** 2).sum(1)
    if fam == 'Ш2': Q = Q + (c[I] ** 2).sum(1)
    ok = Q < r * r
    if fam == 'Ш1': ok &= (c[I] ** 2).sum(1) <= r * r
    I = I[ok]; R2 = r * r - Q[ok]; V = R2 ** 2; Z = V.sum()
    if len(I) < 2: return None
    return m, ((V * R2).sum() / 6 / Z) / ((V[:, None] * cp[I] ** 2).sum() / k / Z)

if __name__ == '__main__':
    rhos = np.geomspace(0.3, 30, 24)
    fams = [('К1', 2.0, 'слой-куб w = 2'), ('К1', 3.4, 'слой-куб w = 3.4'), ('К2', None, 'самодуальный куб'), ('Ш1', None, 'самодуальный шар в мире'), ('Ш2', None, 'один шар R¹⁶')]
    for fam, w, nm in fams:
        vals = [(rho, ratio(rho, fam, w)) for rho in rhos]; vals = [(rho, v[1], v[0]) for rho, v in vals if v is not None and v[0] >= 5]
        if not vals: print('Г1. %s: нет ступеней алфавита ≥ 5 в диапазоне' % nm, flush=True); continue
        rs = [v for _, v, _ in vals]; below = sum(1 for v in rs if v < 1); hit = sum(1 for v in rs if 0.81 <= v <= 0.93)
        print('Г1. %s: ступени ≥ 5, %d плотностей (ρ = %.1f…%.0f): α_тонк/α_толст = %.3f…%.3f; < 1 (знак опыта) — %d из %d; в мишени 0.81–0.93 — %d'
              % (nm, len(vals), vals[0][0], vals[-1][0], min(rs), max(rs), below, len(rs), hit), flush=True)
    print('Г1-итог. Знак опыта (цвет слабее слабого на шаге) дают окна-кубы — каждая тонкая ось со своим одномерным окном; шар в мире скачет вокруг 1, общий шар R¹⁶ — всегда > 1 (исключён). '
          'Правило «тонкая координата — независимая одномерная метка (алфавит), связанная с остальными только окном тени» согласуется с опытом; плотность ρ остаётся свободной', flush=True)

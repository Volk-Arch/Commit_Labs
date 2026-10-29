"""§294: одна гипотеза на всё — поворот самосогласован (как щель): m = M_зерна · exp(−1/(g·χ)), χ — жёсткость моря в канале (выигрыш моря от поворота на единицу амплитуды²),
в тонком мире поколения (5917, 245, 13 — §226) и в канале верх/низ (пара ν^cν^c тяжёлая, §286); одна связь g — по t; предсказание остальных пяти кварков.
χ — из прибора bitworld_31 (тонкие импульсы — спектр мира поколения, толстые — до общей обрезки)."""
import os, numpy as np, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__)); os.chdir(_D)
src = open('bitworld_31.py', encoding='utf-8').read(); src = src[:src.index("for m_ in (5917, 245, 13):")]
g0 = {'__file__': os.path.abspath('bitworld_31.py'), '__name__': 'x'}; exec(src, g0)
E, MR, X, spec, Lam, rng = g0['E'], g0['MR'], g0['X'], g0['spec'], g0['Lam'], g0['rng']; N = int(os.environ.get('NPW', '3000'))
chi = {}
for m_ in (5917, 245, 13):
    lam = spec[m_]; P = np.zeros((N, 10)); u = rng.normal(size=(N, 6)); u /= np.linalg.norm(u, axis=1, keepdims=True); P[:, :6] = u * rng.choice(lam, N)[:, None]
    w = rng.normal(size=(N, 4)); w /= np.linalg.norm(w, axis=1, keepdims=True); P[:, 6:] = w * (Lam * rng.random(N) ** 0.25)[:, None]
    R = 1e4 * Lam; F = 0.05 * Lam; ER = E(P, R * MR)
    for k, nm in (('C·b₅†', 'верх'), ('C·b₅', 'низ')): chi[(m_, nm)] = -(E(P, R * MR + F * X[k]) - ER) / F ** 2 / Lam
    print('мир %5d: χ верх %.4f, χ низ %.4f' % (m_, chi[(m_, 'верх')], chi[(m_, 'низ')]), flush=True)
Mg = 1.22e22 / 5.5   # МэВ: зерно 5.5 ℓ_P
exp_ = {('верх', 5917): 172.7e3, ('верх', 245): 1270, ('верх', 13): 2.16, ('низ', 5917): 4180, ('низ', 245): 93.4, ('низ', 13): 4.67}
g = 1 / (chi[(5917, 'верх')] * np.log(Mg / exp_[('верх', 5917)]))
print('связь g по t: %.4f;  1/(gχ_t) = %.1f' % (g, 1 / (g * chi[(5917, 'верх')])))
for nm in ('верх', 'низ'):
    for m_ in (5917, 245, 13):
        m = Mg * np.exp(-1 / (g * chi[(m_, nm)])); print('  %-4s мир %5d: модель %.3g МэВ, опыт %.3g, модель/опыт %.2g' % (nm, m_, m, exp_[(nm, m_)], m / exp_[(nm, m_)]))

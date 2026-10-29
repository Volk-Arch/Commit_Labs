"""§287: несимметрия верх/низ (§286) в тонком мире каждого поколения: тонкие импульсы — спектр оператора порядка мира поколения (5917 — весь мир, 245, 13 — вложенные, §226),
толстые — равномерно в 4-шаре до общей обрезки Λ (наибольшее |λ| всего мира); пара ν^cν^c тяжёлая. Жёсткость верх/низ по поколениям."""
import os, numpy as np, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__)); os.chdir(_D)
src = open('induced_31.py', encoding='utf-8').read(); src = src[:src.index("sh = sorted(set(np.round(y2, 9)))")]
gi = {'__file__': os.path.abspath('induced_31.py'), '__name__': 'x'}; exec(src, gi)
H_of, y2 = gi['H_of'], gi['y2']
lam0 = np.abs(np.load(os.path.join(_D, '..', '..', 'work', 'ad_tower.npz'))['lam']); Lam = lam0.max()
spec = {5917: lam0}
for m_, s2 in ((245, 1.1459), (13, 0.382)):
    ls = np.where(y2 <= s2 + 1e-9)[0]; assert len(ls) == m_; spec[m_] = np.abs(la.eigvalsh(gi['H_of'](ls)))
src = open('bitsea_31.py', encoding='utf-8').read(); head = src[:src.index("R = float(os.environ.get('R'")]
os.environ.setdefault('NP', '10'); g = {'__file__': os.path.abspath('bitsea_31.py'), '__name__': 'x'}; exec(head, g)
E, MR, X = g['E'], g['MR'], g['X']; rng = np.random.default_rng(3); N = int(os.environ.get('NPW', '3000'))
for m_ in (5917, 245, 13):
    lam = spec[m_]; P = np.zeros((N, 10)); u = rng.normal(size=(N, 6)); u /= np.linalg.norm(u, axis=1, keepdims=True); P[:, :6] = u * rng.choice(lam, N)[:, None]
    w = rng.normal(size=(N, 4)); w /= np.linalg.norm(w, axis=1, keepdims=True); P[:, 6:] = w * (Lam * rng.random(N) ** 0.25)[:, None]
    R = 1e4 * Lam; F = 0.05 * Lam; ER = E(P, R * MR); a = [(E(P, R * MR + F * X[k]) - ER) / F ** 2 for k in ('C·b₅', 'C·b₅†')]
    print('мир %5d меток (нулей %4.1f %%, медиана |λ| %.2f): жёсткость верх/низ = %.3f' % (m_, 100 * (lam < 1e-8).mean(), np.median(lam), a[1] / a[0]), flush=True)

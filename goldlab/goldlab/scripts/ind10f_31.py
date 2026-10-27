"""Д1-шаг-фермион: тонкая башня 10D-фермиона (тонкий Дирак с Вильсоном и массой стенки, 6 осей, полный спектр по 64 секторам) в наведённой G (журнал `track31-doc` §144).
c_f(μ) — наведённая жёсткость 4D-фермиона Вильсона массы μ (конус `cone4f_31`, R = 7, сетка 12²; массивные точки сошлись, c_f(0) = 0.362, §128); выше μ = 10 — хвост ∝ 1/μ².
Шаг 4D-решётки для башни — шаг слоя a = 4.77·ā₄ (на шаге всех событий ā₄ тонкие метки уже учтены как точки — башня на ā₄ была бы двойным счётом); одна 4D-дираковская мода на пару ±λ."""
import os, sys, math, numpy as np, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
exec(open(os.path.join(_D, 'sec6_31.py'), encoding='utf-8').read().split('# нуль тройки')[0])
A4 = float(os.environ.get('A4', '0.849'))                                            # шаг слоя a (= 4.77·ā₄, ā₄ = 0.178)
MF = np.array([0.05, 0.5, 1, 1.5, 2, 3, 4, 6, 10]); CF = np.array([0.362, 0.2353, 0.1492, 0.1019, 0.0733, 0.0422, 0.0267, 0.0128, 0.0044])                 # массивные точки сошлись уже при R = 7 (проверено R = 9, сетка 16²: те же до 10⁻⁴); m → 0 — сошедшееся 0.362
def cfun(mu): return np.where(mu <= 10, np.exp(np.interp(mu, MF, np.log(CF))), CF[-1] * (10 / np.maximum(mu, 1e-9)) ** 2)
for M in [float(x) for x in os.environ.get('MS', '4.7653,11.7195').split(',')]:
    ev = np.concatenate([la.eigvalsh(((h0 - M * g7 - eb * vp) + (h0 - M * g7 - eb * vp).conj().T) / 2) for h0, g7, vp in blk.values()])
    lam = np.sort(np.abs(ev))[::2]; muk = lam * A4                                       # пары ±λ ⇒ одна дираковская мода
    cf = cfun(muk); tot = cf.sum()
    print('масса стенки M = %.4f: 4D-дираковских мод %d; с μ < 1: %d, < 2: %d; Σ c_f(μ_k) = %.2f = %.0f × c_f(0) ⇒ a/ℓ_P = %.2f ⇒ ā₄/ℓ_P = %.2f (Калуца — Клейн 4.43; ℓ_P/ℓ_P,КК = %.3f)' % (M, len(lam), int((muk < 1).sum()), int((muk < 2).sum()), tot, tot / 0.362, math.sqrt(tot), math.sqrt(tot) / 4.77, 4.43 / (math.sqrt(tot) / 4.77)), flush=True)
print('Д1-шаг-фермион-итог. готово')

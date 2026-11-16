"""ТЯГОТЕЮТ ЛИ ВСЕ ЦЕПОЧКИ ЧАСТИЦЫ — ГАЛО? (журнал track31-doc §584). Частица — сумма по цепочкам: ½ за шаг, −m²/ρ за остановку (поворот массы), K = ½C(1 + (m²/ρ)·½C)⁻¹ ≈ ½J₀(mτ).
Тяготение — счёт поворотов (§553). Вопрос: если тяготеют повороты на ВСЕХ цепочках суммы (каждая со своим весом без знака, ½ за шаг и +m²/ρ за остановку ⇒ K₊ ≈ ½I₀(mτ)),
нет ли вокруг частицы облака тяготеющих поворотов шире и больше видимой частицы (гало)?
Плотность остановок в событии y для частицы x → z: (m²/ρ)·K(x,y)K(y,z)/K(x,z) — со знаком (как читает интерференция) и без знака (все цепочки).
Мерим: сколько всего остановок (без знака — ждём (mT/2)·I₁/I₀ — это и есть масса × время), ширину на срезе в середине против √(T/4m) (расплывание частицы) и долю за тремя ширинами.
Запуск: python halo_11.py."""
import os, sys, math
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import numpy as np
from scipy.special import j0, i0, i1
from goldlab.world.stream import diamond, prec

def run(h=30.0, m=0.2, rho=1.0):
    X, rho = diamond(h, dim=2, rho=rho); n = len(X); K0 = 0.5 * prec(X, X).astype(float); a = m * m / rho; I = np.eye(n)
    Ks = K0 @ np.linalg.inv(I + a * K0); Ka = K0 @ np.linalg.inv(I - a * K0)
    ix = int(np.argmin(X[:, 0])); iz = int(np.argmax(X[:, 0])); d = X[iz] - X[ix]; T = math.sqrt(d[0] ** 2 - d[1] ** 2)
    ss = a * Ks[ix] * Ks[:, iz] / Ks[ix, iz]; sa = a * Ka[ix] * Ka[:, iz] / Ka[ix, iz]
    mid = np.abs(X[:, 0]) < 1.5; r = np.abs(X[:, 1]); w0 = math.sqrt(T / (4 * m))
    wa = math.sqrt((sa[mid] * r[mid] ** 2).sum() / sa[mid].sum()); far = sa[mid & (r > 3 * w0)].sum() / sa[mid].sum()
    neg = -ss[ss < 0].sum() / np.abs(ss).sum()
    return dict(n=n, mT=m * T, K=Ks[ix, iz], J0=0.5 * j0(m * T), Kp=Ka[ix, iz], I0=0.5 * i0(m * T),
                stops_all=sa.sum(), stops_exp=0.5 * m * T * i1(m * T) / i0(m * T), stops_signed=ss.sum(), width=wa, width0=w0, far=far, neg=neg)

if __name__ == '__main__':
    for h, m in [(20, .2), (30, .1), (30, .2), (40, .2), (30, .3)]:
        R = run(h, m)
        print(f"h={h} m={m} (событий {R['n']}, mT = {R['mT']:.1f}): K₊ {R['Kp']:.3g} / ½I₀ {R['I0']:.3g}; остановок без знака {R['stops_all']:.2f} (масса×время {R['stops_exp']:.2f}), "
              f"со знаком {R['stops_signed']:.2f} (доля отрицательных {R['neg']:.2f}); ширина {R['width']:.2f} / √(T/4m) {R['width0']:.2f}; за 3 ширинами {R['far']:.4f}", flush=True)

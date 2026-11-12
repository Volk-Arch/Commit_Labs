"""Главный вопрос, шаг 2: киральность и малая масса от стенки на краю окна тени (Каплан/Шамир) — есть ли у кристалла «толщина» дополнительного измерения (журнал `track31-doc` §40).
Механизм стенки: лёгкие киральные моды живут на краях дополнительного измерения, масса — перекрытие мод с двух краёв ~ e^{−κL_s}, L_s — число шагов поперёк. Тень кристалла —
дополнительные измерения с краем (окно). Но шаг частицы по миру (связь) — это и шаг по тени (сопряжение разности), и он не мал: меряем, сколько шагов связи укладывается в
поперечник окна 2r (это и есть L_s) при разных плотностях. Эталон механизма — стенка Шамира (свободный Дирак, L_s слоёв, масса Вильсона M): масса лёгкой моды против L_s."""
import os, sys, math, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab import worlds as Wd
from goldlab.core import r_for_density
TAU = (1 + 5 ** .5) / 2; TP = -1 / TAU

def conj(x, is_t):
    out = np.zeros_like(x)
    for bb in range(-80, 81):
        aa = np.round(x - bb * TAU); ok = np.abs(aa + bb * TAU - x) < 1e-7; out[ok] = (aa + bb * TP)[ok]
    return out * (math.sqrt(-TP) if is_t else 1.0)

if __name__ == '__main__':
    for rho, H in ((4.0, 7.0), (16.0, 5.0), (64.0, 3.5)):
        w = Wd.gold31(rho, 'diamond', H=H); X = w.X.copy(); r = r_for_density(rho, 4)
        S = np.c_[conj(X[:, 0] / math.sqrt(TAU), True), conj(X[:, 1], False), conj(X[:, 2], False), conj(X[:, 3], False)]
        print('ρ = %g: событий %d, окно r = %.3f; |тень| ≤ r у всех: %s' % (rho, len(X), r, bool((np.linalg.norm(S, axis=1) <= r + 1e-6).all())), flush=True)
        d = X[None] - X[:, None]; C = (d[..., 0] > 0) & (d[..., 0] ** 2 - (d[..., 1:] ** 2).sum(-1) > 1e-12); N = C.astype(np.float32) @ C.astype(np.float32); L = C & (N < 0.5)
        tp = np.sqrt(np.maximum(d[..., 0] ** 2 - (d[..., 1:] ** 2).sum(-1), 0)); ii, jj = np.nonzero(L); tl = tp[ii, jj]; near = tl <= np.quantile(tl, 0.1)
        ds = np.linalg.norm(S[jj] - S[ii], axis=1); dw = np.linalg.norm(X[jj, 1:] - X[ii, 1:], axis=1)
        print('   связи: шаг по миру (пространство) медиана %.3f; шаг по тени медиана %.3f (ближайшие 10 %% связей: %.3f); поперечник окна 2r = %.3f → L_s = 2r/шаг тени ≈ %.2f (ближайшие: %.2f)'
              % (np.median(dw), np.median(ds), np.median(ds[near]), 2 * r, 2 * r / np.median(ds), 2 * r / np.median(ds[near])), flush=True)
    # эталон механизма: стенка Шамира (1+1-мерная «поверхность» × L_s слоёв), свободный Дирак, масса Вильсона M в дополнительном направлении: масса лёгкой моды при p = 0
    print('эталон стенки (Шамир, масса Вильсона M = 0.9 в дополнительном направлении): масса лёгкой моды при p = 0 против числа слоёв L_s:', flush=True)
    M = 0.9
    for Ls in (1, 2, 3, 4, 6, 8, 12):
        # трансфер-матрица в 5-м направлении: ψ_{s+1} = (1 − M)ψ_s для моды p = 0 → перекрытие краёв ~ |1 − M|^{L_s}; точный счёт — наименьшее сингулярное значение оператора
        D = np.zeros((2 * Ls, 2 * Ls))
        for s in range(Ls):
            D[s, s] = 1 - M; D[Ls + s, Ls + s] = 1 - M                                        # (Wilson-член −M + 1 на диагонали в направлении s)
            if s + 1 < Ls: D[s, s + 1] = -1; D[Ls + s + 1, Ls + s] = -1                         # прыжки P₋ вперёд, P₊ назад (киральные проекторы)
        sv = np.linalg.svd(D, compute_uv=False)
        print('   L_s = %2d: масса лёгкой моды %.2e (|1 − M|^{L_s} = %.2e)' % (Ls, sv.min(), abs(1 - M) ** Ls), flush=True)

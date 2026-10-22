"""Трек 3+1, шаг 2б.2–3: срез и координаты на срезе из порядка — тем же кодом, что в 1+1 (журнал `track31-doc` §4). Без формул 3+1:
  • размерность d̂ — доля сравнимых пар (same31.mm_dim);
  • время события — тождество ромбового мира в любой размерности: прошлое P и будущее F события, считанные ОТНОСИТЕЛЬНО МИРА,
    τ_b = 2h(P/n)^{1/d̂}, τ_t = 2h(F/n)^{1/d̂}, t̂ = (τ_b² − τ_t²)/(4h) (τ_b² = (t + h)² − r², τ_t² = (h − t)² − r²);
  • срез — максимальная антицепь, набранная по |t̂| (как slice_order 1+1);
  • проверки (вместо «между», которое есть только на линии): «без дыр» — каждое событие у среза сравнимо хотя бы с одним событием среза (это и есть
    максимальность = срез Коши), «тонкий» — разброс настоящего t на срезе в зёрнах, «ровный» — плотность событий среза по объёму;
  • координаты x̂ на срезе: шкалирование по сравнимым парам с τ̂² = (2h)²((N + ½)/n)^{2/d̂} (интервал счётом относительно мира) + SMACOF,
    размерность вложения — round(d̂) − 1; расстояния между событиями среза — x̂ (далеко) и симметрическая разность прошлых/будущих (коротко)."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import os, math, time, numpy as np
from goldlab import worlds as Wd
import same31 as S
from goldlab.instruments31 import slice31_counts_time as counts_time, slice31_antichain as antichain, slice31_embed as embed, slice31_symdiff as symdiff, slice31_align as align, slice31_build as build   # приборы — goldlab/instruments31.py


if __name__ == '__main__':
    rho = float(os.environ.get('RHO', '2')); h = float(os.environ.get('HH', '6')); T0 = time.time()
    X, C, d, th, rh, A, Y, I = build(rho, h); n = len(X); g = I['grain']; t = X[:, 0]; r = np.linalg.norm(X[:, 1:], axis=1)
    print('мир 3+1 ρ = %g, h = %g: %d событий; d̂ = %.3f; зерно %.3f; время из счёта: ошибка t̂ (внутри, |t| + r < h − 1.5) %.3f   %.0f с'
          % (rho, h, n, d, g, np.abs(th - t)[np.abs(t) + r < h - 1.5].mean(), time.time() - T0), flush=True)
    # срез: внутренняя часть (r < h − 2) — края ромба срезу не принадлежат
    Rin = h - 2.0; Ai = A[r[A] < Rin]; tA = t[Ai]
    near = np.nonzero((np.abs(t) < 1.0 * g) & (r < Rin - g))[0]; rel = C | C.T; hit = rel[np.ix_(near, A)].any(1) | np.isin(near, A)
    vol = 4 * math.pi * Rin ** 3 / 3; nnd = []
    Xa = X[Ai, 1:]; Dt = np.linalg.norm(Xa[:, None] - Xa[None], axis=-1); np.fill_diagonal(Dt, np.inf); nnd = Dt.min(1)
    shells = [((r[Ai] >= lo) & (r[Ai] < lo + 1)).sum() / (4 * math.pi / 3 * ((lo + 1) ** 3 - lo ** 3)) for lo in range(0, int(Rin))]
    print('срез (максимальная антицепь по |t̂| < %.2f): %d событий, внутри r < %.1f — %d (плотность %.3f на ед. объёма; по оболочкам r: %s)'
          % (1.5 * g, len(A), Rin, len(Ai), len(Ai) / vol, ' '.join('%.2f' % v for v in shells)), flush=True)
    print('   тонкий: разброс настоящего t на срезе %.3f (= %.2f зерна), |t| макс %.2f; без дыр: события у среза (|t| < зерна) сравнимы со срезом — %.4f (%d из %d);'
          ' ближайший сосед на срезе %.3f ± %.3f (мин %.3f)' % (tA.std(), tA.std() / g, np.abs(tA).max(), hit.mean(), hit.sum(), len(hit), nnd.mean(), nnd.std(), nnd.min()), flush=True)
    # координаты на срезе
    Ya = align(Y[Ai], X[Ai, 1:]); e = np.linalg.norm(Ya - X[Ai, 1:], axis=1)
    Dh = np.linalg.norm(Y[Ai][:, None] - Y[Ai][None], axis=-1); iu = np.triu_indices(len(Ai), 1); dtru = Dt[iu]; dh = Dh[iu]
    k = np.polyfit(dtru, dh, 1)
    print('   координаты x̂ на срезе: ошибка положения %.3f (%.2f зерна; центр r < 2: %.3f); расстояния σ̂ = %.3f·σ %+.3f, разброс после линейной поправки %.3f (%.2f зерна)   %.0f с'
          % (e.mean(), e.mean() / g, e[r[Ai] < 2].mean(), k[0], k[1], np.std(dh - np.polyval(k, dtru)) / k[0], np.std(dh - np.polyval(k, dtru)) / k[0] / g, time.time() - T0), flush=True)
    sd = symdiff(C, Ai)[iu]
    for lo, hi in [(0, 1.5), (1.5, 3), (3, 6), (6, 12)]:
        s_ = (dtru >= lo) & (dtru < hi)
        if s_.sum() < 20: continue
        k1 = np.polyfit(dtru[s_], dh[s_], 1); k2 = np.polyfit(dtru[s_], sd[s_], 1)
        print('      σ ∈ [%g, %g): пар %d; разброс x̂ %.3f; разброс △ %.3f (в единицах σ)' % (lo, hi, s_.sum(), np.std(dh[s_] - np.polyval(k1, dtru[s_])) / k1[0], np.std(sd[s_] - np.polyval(k2, dtru[s_])) / abs(k2[0])), flush=True)

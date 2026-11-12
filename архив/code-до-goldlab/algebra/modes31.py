"""Трек 3+1, шаг 2б.4–6: моды среза, вакуум на срезе, шаг срез → срез — как кварк 1+1 на срезе (gap_chain.h0_fourier), тем же путём (журнал `track31-doc` §4).
Из порядка: срез (антицепь по t̂), следующие срезы — минимальные события будущего предыдущего (S' = min J⁺(S)), время t̂ и координаты x̂ (slice31),
масса m — из счёта (same31). Масштаб x̂ — по радиусу из счёта r̂ (тождество ромба), не по настоящим координатам.
  4) моды: плоские волны на событиях среза с весом ячейки w = 1/ρ_среза, полоса |k| ≤ K, где число мод = число событий (шар Дебая в d̂ − 1 измерениях);
     полнота: G = ΦΦ† (на равномерной решётке G = 1) — спектр G;
  5) вакуум: E(k) = √(k² + m²) (оболочка, которую дал счёт); h₀ = G^{−½}ΦEΦ†G^{−½}; равновременный ⟨φφ⟩ = ½h₀⁻¹/w — против непрерывной m K1(mσ)/(4π²σ)
     (безмассовая 1/(4π²σ²)); у зерна сингулярность обрезается самими модами;
  6) шаг: волна положительной частоты ψ на срезе S переносится на S' как ψ'_a = Σ_k Φ'_{ak} e^{−iE_k Δt̂_a} c_k, c = Φ⁺ψ (Δt̂ — по каждому событию: срез из
     порядка может быть неровным); пакет с импульсом k₀ — через цепочку срезов: центр против t (скорость k₀/E), норма."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import os, math, time, numpy as np
from scipy.special import k1
import slice31 as SL
import same31 as S

def next_slices(C, A, nsl, pool):
    """S_{j+1} = минимальные события будущего S_j (внутри pool) — антицепь из одного порядка."""
    out = [A]; cur = A
    for _ in range(nsl):
        fut = C[cur].any(0) & pool; idx = np.nonzero(fut)[0]
        mins = idx[~C[np.ix_(idx, idx)].any(0)]                # ничто из будущего не раньше их
        out.append(mins); cur = mins
    return out

def scale_from_counts(Y, rh, sel, h):
    """масштаб и центр x̂ по радиусу из счёта: s·|Y − c| ≈ r̂ на событиях с r̂ ∈ [1.5, h − 1.5]."""
    from scipy.optimize import least_squares
    m = sel & (rh > 1.5) & (rh < h - 1.5)
    f = lambda q: q[0] * np.linalg.norm(Y[m] - q[1:], axis=1) - rh[m]
    s_ = least_squares(f, np.r_[1.0, Y[m].mean(0)]); return s_.x[0], s_.x[1:]

def kgrid(K, dk):
    g = np.arange(-K, K + 1e-9, dk); KX = np.stack(np.meshgrid(g, g, g, indexing='ij'), -1).reshape(-1, 3); return KX[np.linalg.norm(KX, axis=1) <= K]

def Phi(y, KX, w, dk): return np.exp(1j * y @ KX.T) * math.sqrt(w * dk ** 3 / (2 * math.pi) ** 3)

def msqrt_inv(G, eps=1e-6):
    e, V = np.linalg.eigh(G); e = np.maximum(e, eps); return (V / np.sqrt(e)) @ V.conj().T, e

if __name__ == '__main__':
    rho = float(os.environ.get('RHO', '2')); h = float(os.environ.get('HH', '6')); m = float(os.environ.get('MM', '0.4')); T0 = time.time()
    cache = os.environ.get('CACHE', '')
    X = SL.Wd.gold31(rho, 'diamond', H=2 * h).X; X = X[np.argsort(X[:, 0], kind='stable')]; n = len(X); C = S.order_matrix(X); d, _ = S.mm_dim(C); g = rho ** -0.25
    th, rh = SL.counts_time(C, h, d); A = SL.antichain(C, th, 1.5 * g); slab = np.abs(th) < float(os.environ.get('SLAB', '2.2'))
    sl = next_slices(C, A, int(os.environ.get('NSL', '6')), slab)
    if cache and os.path.exists(cache): Y = np.load(cache)['Y']
    else:                                                          # вложение по всему миру (по слою у среза теряется масштаб)
        Y = SL.embed(C, th, rh, h, d, int(round(d)) - 1, iters=int(os.environ.get('IT', '150')))
        if cache: np.savez(cache, Y=Y)
    sc, cen = scale_from_counts(Y, rh, slab & (rh < h - 1.5), h); Y = (Y - cen) * sc; sel = np.nonzero(slab)[0]
    r = np.linalg.norm(X[:, 1:], axis=1); t = X[:, 0]
    print('мир ρ = %g, h = %g: %d событий, d̂ %.3f, зерно %.3f; слой у среза %d событий; масштаб x̂ по r̂ из счёта ×%.3f   %.0f с' % (rho, h, n, d, g, len(sel), sc, time.time() - T0), flush=True)
    for j, Sj in enumerate(sl):
        print('   срез %d: %d событий; настоящее t = %.3f ± %.3f; t̂ = %.3f ± %.3f' % (j, len(Sj), t[Sj].mean(), t[Sj].std(), th[Sj].mean(), th[Sj].std()), flush=True)
    # 4) моды на срезе 0 (внутри шара радиуса Rin по x̂)
    Rin = float(os.environ.get('RIN', '3.6')); A0 = sl[0][rh[sl[0]] < Rin]; y0 = Y[A0]; nA = len(A0)            # внутренние — по радиусу из счёта r̂ (у экватора мира вложение складывается)
    rho_s = nA / (4 * math.pi * Rin ** 3 / 3); w = 1 / rho_s; K = (6 * math.pi ** 2 * rho_s) ** (1 / 3); dk = float(os.environ.get('DK', '0.55'))
    KX = kgrid(K, dk); F0 = Phi(y0, KX, w, dk); G = F0 @ F0.conj().T; Gi, ge = msqrt_inv(G)
    # ошибка x̂ → настоящие (только для сверки)
    Xa = X[A0, 1:]; U_, _, Vt_ = np.linalg.svd((y0 - y0.mean(0)).T @ (Xa - Xa.mean(0))); ya = (y0 - y0.mean(0)) @ (U_ @ Vt_) + Xa.mean(0)
    print('4) моды: срез %d событий в шаре r̂ < %.1f (ошибка положения после поворота %.3f = %.2f зерна); полоса K = %.2f (k·зерно %.2f), мод %d;'
          ' полнота G = ΦΦ†: собственные числа %.3f … %.3f (медиана %.3f; < 0.5 — %d, > 1.5 — %d)'
          % (nA, Rin, np.linalg.norm(ya - Xa, axis=1).mean(), np.linalg.norm(ya - Xa, axis=1).mean() / g, K, K * g, len(KX), ge.min(), ge.max(), np.median(ge), (ge < 0.5).sum(), (ge > 1.5).sum()), flush=True)
    for kt in [0.5, 1.0, 2.0, 3.0]:
        errs = []
        for u in [(1, 0, 0), (0, 1, 0), (1, 1, 1), (1, (1 + 5 ** .5) / 2, 0)]:
            kk = kt * np.array(u, float) / np.linalg.norm(u); f = np.exp(1j * y0 @ kk) * np.exp(-np.sum(y0 ** 2, 1) / (2 * 1.5 ** 2)); fr = G @ f      # G — проектор на полосу; волна в полосе должна пройти без потерь
            errs.append(np.linalg.norm(fr - f) / np.linalg.norm(f))
        print('   волна |k| = %.1f (в гауссе 1.5) через полосу: потеря %.3f … %.3f по направлениям' % (kt, min(errs), max(errs)), flush=True)
    # 5) вакуум на срезе
    for mm in sorted({0.0, m}):
        E = np.sqrt(np.sum(KX ** 2, 1) + mm * mm); E = np.maximum(E, 1e-3)
        h0 = Gi @ (F0 * E) @ F0.conj().T @ Gi; h0 = 0.5 * (h0 + h0.conj().T); ev, V = np.linalg.eigh(h0)
        Wv = 0.5 * ((V / np.maximum(ev, 1e-3)) @ V.conj().T).real / w
        D = np.linalg.norm(y0[:, None] - y0[None], axis=-1); Dt_ = np.linalg.norm(Xa[:, None] - Xa[None], axis=-1); iu = np.triu_indices(nA, 1); rr = rh[A0]
        inner = (rr[:, None] < Rin - 1.2) & (rr[None, :] < Rin - 1.2); iu = tuple(q[inner[iu]] for q in iu)
        ref = (lambda s_: mm * k1(mm * s_) / (4 * math.pi ** 2 * s_)) if mm > 0 else (lambda s_: 1 / (4 * math.pi ** 2 * s_ ** 2))
        line = []
        for lo, hi in [(0.4, 0.8), (0.8, 1.2), (1.2, 1.8), (1.8, 2.6), (2.6, 3.6)]:
            s_ = (Dt_[iu] >= lo) & (Dt_[iu] < hi)
            if s_.sum() > 5: line.append('σ∈[%.1f,%.1f): %.3f' % (lo, hi, np.median(Wv[iu][s_] / ref(Dt_[iu][s_]))))
        dg = np.diag(Wv)[rr < Rin - 1.2].mean()
        print('5) вакуум на срезе, m = %g: спектр h₀ %.3f … %.3f (отрицательных %d); ⟨φφ⟩ / непрерывная по настоящему σ: %s; у зерна (диагональ) %.3f = непрерывная при σ = %.3f'
              % (mm, ev.min(), ev.max(), (ev < 0).sum(), '; '.join(line), dg, (1 / (4 * math.pi ** 2 * dg)) ** 0.5 if mm == 0 else float('nan')), flush=True)
    # 6) шаг срез → срез: пакет с импульсом k0 по x
    E = np.sqrt(np.sum(KX ** 2, 1) + m * m); Fp = np.linalg.pinv(F0)
    for k0 in ([float(v) for v in os.environ.get('K0', '0.6,1.2').split(',')] if os.environ.get('STEP', '0') == '1' else []):
        psi = np.exp(1j * k0 * y0[:, 0]) * np.exp(-np.sum(y0 ** 2, 1) / (2 * 1.2 ** 2)); c = Fp @ psi
        cur = psi; cur_ids = A0; cur_t = th[A0]; rows = []; nrm0 = np.sum(np.abs(psi) ** 2) * w
        for j in range(1, len(sl)):
            ids = sl[j][rh[sl[j]] < Rin]; yj = Y[ids]; Fj = Phi(yj, KX, w, dk); Fpj = np.linalg.pinv(Fj)
            dtj = th[ids] - cur_t.mean()                                   # Δt̂ по событию — от среднего t̂ прошлого среза
            # шаг: из текущих амплитуд мод — на события следующего среза с их Δt̂
            nxt = (Fj * np.exp(-1j * np.outer(dtj, E))) @ c; c_new = Fpj @ nxt
            p2 = np.abs(nxt) ** 2; nr = p2.sum() * w; xc = (p2 * yj[:, 0]).sum() / p2.sum(); tt = (p2 * th[ids]).sum() / p2.sum()      # всё — в координатах порядка
            rows.append((tt, xc, nr / nrm0)); c = c_new; cur_t = th[ids]
        tt = np.array([q[0] for q in rows]); xc = np.array([q[1] for q in rows])
        vel = np.polyfit(tt, xc, 1)[0] if len(tt) > 2 and np.ptp(tt) > 0 else float('nan')
        print('6) пакет k₀ = %.1f: срезов %d, t̂ до %.2f; скорость центра (x̂ по t̂) %.3f (k₀/E = %.3f); норма по срезам %s'
              % (k0, len(rows), tt.max(), vel, k0 / math.sqrt(k0 * k0 + m * m), ' '.join('%.3f' % q[2] for q in rows)), flush=True)
    print('   %.0f с' % (time.time() - T0), flush=True)

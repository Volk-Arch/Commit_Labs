"""Трек 3+1, блок 11: закон Y или Δ для трёх кварков на больших расстояниях — чтение сохранённых петель Вильсона (`ym31`, SAVE=…npz; журнал `track31-doc` §25).
Петли сняты ym31 (SU(3) на решётке счёта, временные связи — среднее по окружению, пространственные — сглажены). Здесь — только чтение:
V(R) = −ln W(T + 1)/W(T) (кварк — антикварк и барион, ошибка — складной нож по конфигурациям, несколько цепочек склеиваются);
кварк — антикварк: A + σR − e/R (R ≥ 2). Барион: три плеча длины R вдоль осей среза ⇒ L_Y = √6 R, полупериметр Δ: ½Σr_ij = (3/√2)R = 0.866 L_Y.
Кулоновская часть бариона — ½e Σ1/r_ij (обмен одним глюоном: ½ от пары), из подгонки пары. Местный наклон dV₃/dL_Y / σ: закон Y → 1, закон Δ → 0.866."""
import os, sys, math, numpy as np

def jack(f, X):
    full = f(X.mean(0)); js = np.array([f(np.delete(X, i, 0).mean(0)) for i in range(len(X))]); return full, np.sqrt((len(X) - 1) * ((js - js.mean(0)) ** 2).sum(0))

def blocks(X, b):
    n = len(X) // b; return X[:n * b].reshape(n, b, *X.shape[1:]).mean(1)

if __name__ == '__main__':
    files = sys.argv[1:]; Z = [np.load(f) for f in files]
    W = np.concatenate([z['W'] for z in Z]); W3 = np.concatenate([z['W3'] for z in Z]); P = np.concatenate([z['P'] for z in Z]); B = int(os.environ.get('BIN', '2'))
    Wb, W3b = blocks(W, B), blocks(W3, B); Rm = W.shape[1] - 1; R3m = W3.shape[1] - 1; Tm = W.shape[2] - 1; st = int(Z[0]['TSTEP']) if 'TSTEP' in Z[0] else 1
    print('конфигураций %d (цепочек %d, β = %g, %d⁴, multihit %d); блоки по %d; плакет %.4f' % (len(W), len(Z), float(Z[0]['beta']), int(Z[0]['L']), int(Z[0]['MH']), B, P.mean()))
    Rs = np.arange(1, Rm + 1, dtype=float); R3s = np.arange(1, R3m + 1, dtype=float)
    veff = lambda w, T: -np.log(np.maximum(w[1:, T + st], 1e-300) / np.maximum(w[1:, T], 1e-300)) / st
    for T in range(st, Tm - st + 1, st):
        if not np.isfinite(W[0, 1:, T + st]).all(): continue
        V, dV = jack(lambda w: veff(w, T), Wb)
        V3, dV3 = jack(lambda w: veff(w, T), W3b)
        print('T = %d→%d: V(R) = %s\n          V₃(R) = %s' % (T, T + st, ' '.join('%.4f±%.4f' % a for a in zip(V, dV)), ' '.join('%.4f±%.4f' % a for a in zip(V3, dV3))))
    T = int(os.environ.get('TF', '3')); T3 = int(os.environ.get('TF3', '3')); R0 = int(os.environ.get('RMIN', '2')); RQ = int(os.environ.get('RMINQ', '2'))   # пара: R ≥ 2 (multihit — линии не соседи)
    _, dVw = jack(lambda w: veff(w, T), Wb); wq = 1 / np.maximum(np.nan_to_num(dVw, nan=1e9), 1e-6)
    def fitq(w):
        V = veff(w, T); m = (Rs >= RQ) & np.isfinite(V)
        A = np.stack([np.ones(m.sum()), Rs[m], -1 / Rs[m]], 1) * wq[m, None]; return np.linalg.lstsq(A, V[m] * wq[m], rcond=None)[0]
    _, dV3w = jack(lambda w: veff(w, T3), W3b); R1 = int(os.environ.get('RMAX3', str(R3m))); wts = 1 / np.maximum(np.nan_to_num(dV3w, nan=1e9), 1e-6)
    def y_slopes(args):
        w, w3 = args
        c = fitq(w); V3 = veff(w3, T3); y = V3 + 0.5 * c[2] * 3 / (math.sqrt(2) * R3s)
        LY = math.sqrt(6) * R3s; loc = np.diff(y) / np.diff(LY) / c[1]
        m = (R3s >= R0) & (R3s <= R1) & np.isfinite(y); g = np.polyfit(LY[m], y[m], 1, w=wts[m])[0] / c[1]
        rr = math.sqrt(2) * R3s; Vint = c[0] + c[1] * rr - c[2] / rr                                     # пара на расстоянии сторон треугольника √2R (подгонка — интерполяция)
        D = V3 - 1.5 * Vint; dloc = np.diff(D) / (0.328 * c[1])                                            # закон Δ: D = const; закон Y: D растёт как σ(√6 − 3/√2)R = 0.328σR
        return np.concatenate([[c[1], c[2], g], loc, D, dloc])
    X = np.concatenate([Wb.reshape(len(Wb), -1), W3b.reshape(len(W3b), -1)], 1); sh = Wb.shape[1:]
    f = lambda v: y_slopes((v[:np.prod(sh)].reshape(sh), v[np.prod(sh):].reshape(W3b.shape[1:])))
    r, dr = jack(f, X)
    print('== кварк — антикварк (T = %d→%d, R ≥ %d, веса 1/ошибка): σa² = %.4f ± %.4f, e = %.3f ± %.3f' % (T, T + st, RQ, r[0], dr[0], r[1], dr[1]))
    print('== барион (T = %d→%d): наклон по L_Y (R = %d…%d, веса 1/ошибка) σ₃/σ = %.3f ± %.3f (закон Y → 1, закон Δ → 0.866)' % (T3, T3 + st, R0, R1, r[2], dr[2]))
    nl = R3m - 1; loc, dlo = r[3:3 + nl], dr[3:3 + nl]; D, dD = r[3 + nl:3 + nl + R3m], dr[3 + nl:3 + nl + R3m]; dl, ddl = r[3 + nl + R3m:], dr[3 + nl + R3m:]
    print('   местный наклон dV₃/dL_Y / σ между R и R + 1: ' + '; '.join('R = %d→%d (L_Y %.1f→%.1f a): %.3f ± %.3f' % (k + 1, k + 2, math.sqrt(6) * (k + 1), math.sqrt(6) * (k + 2), a, b) for k, (a, b) in enumerate(zip(loc, dlo))))
    print('   без σ в знаменателе: D(R) = V₃(R) − 3/2·V(√2R) (закон Δ — постоянна; закон Y — растёт как 0.328σR): ' + ' '.join('%.4f±%.4f' % z for z in zip(D, dD)))
    print('   рост D между R и R + 1 в единицах 0.328σ (Δ → 0, Y → 1): ' + '; '.join('R = %d→%d: %.2f ± %.2f' % (k + 1, k + 2, a, b) for k, (a, b) in enumerate(zip(dl, ddl))))

"""Киральность на золотом кристалле — наследник `chirality-doc` (архив: модель «фаз», чётность ранжировки приращений; понижена, т. к. перешкалирование шкал переворачивало
знак у половины пар) — журнал `track31-doc` §46.
Здесь координаты — фиксированные числа Z[τ] (перешкалировать нечего), а ручность связи вычисляется из неё самой: f(d) = Δx·Δy·Δz·(Δx² − Δy²)(Δy² − Δz²)(Δz² − Δx²) —
наименьший инвариант группы поворотов куба (24), нечётный при отражении (у самых коротких связей — перестановки (1/τ², 1/τ, 1): чётные и нечётные, как два зеркальных икосаэдра).
Проверяем: 1) инвариантность к поворотам куба и смену знака при зеркале (как контроль в chirality-doc: поворот — 0, зеркало — всё);
2) **сохраняется ли ручность связи при бустах кристалла** (p = τ, q = 1 вдоль осей) — физическая метка или зависит от системы отсчёта; 3) поровну ли левых и правых (ядро P-симметрично)."""
import os, sys, math, itertools, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab import worlds as Wd
TAU = (1 + 5 ** .5) / 2

def f(v):
    x, y, z = v[..., 1], v[..., 2], v[..., 3]
    return x * y * z * (x * x - y * y) * (y * y - z * z) * (z * z - x * x)

def boost(v, ax, n=1):
    """буст кристалла вдоль оси ax в физических координатах (T = √τ t): быстрота η, ch η = τ (p = τ, q = 1, p² − τq² = 1) — точный, переводит кристалл в себя."""
    eta = math.acosh(TAU) * n; c, s = math.cosh(eta), math.sinh(eta); w = v.copy()
    w[..., 0] = c * v[..., 0] + s * v[..., ax]; w[..., ax] = s * v[..., 0] + c * v[..., ax]; return w

if __name__ == '__main__':
    H = float(os.environ.get('HW', '9')); w = Wd.gold31(4.0, 'diamond', H=H); X = w.X
    d = X[None] - X[:, None]; C = (d[..., 0] > 0) & (d[..., 0] ** 2 - (d[..., 1:] ** 2).sum(-1) > 1e-12); N = C.astype(np.float32) @ C.astype(np.float32); L = C & (N < 0.5)
    ii, jj = np.nonzero(L); D = d[ii, jj]; tp = np.sqrt(np.maximum(D[:, 0] ** 2 - (D[:, 1:] ** 2).sum(-1), 0)); fv = f(D); nz = np.abs(fv) > 1e-9
    print('мир ρ = 4, ромб H = %g: связей %d; с определённой ручностью (f ≠ 0) %.3f; левых (f < 0) %.4f, правых %.4f' % (H, len(D), nz.mean(), (fv[nz] < 0).mean(), (fv[nz] > 0).mean()), flush=True)
    # 1. повороты куба и зеркало
    rots = []
    for perm in itertools.permutations(range(3)):
        for sg in itertools.product((1, -1), repeat=3):
            M = np.zeros((3, 3))
            for i, j in enumerate(perm): M[i, j] = sg[i]
            rots.append(M)
    rot = [M for M in rots if round(np.linalg.det(M)) == 1]; mir = [M for M in rots if round(np.linalg.det(M)) == -1]
    def flip_frac(M):
        Dm = D.copy(); Dm[:, 1:] = D[:, 1:] @ M.T; g = f(Dm); return (np.sign(g[nz]) != np.sign(fv[nz])).mean()
    print('1. повороты куба (24): доля связей со сменой ручности — max %.4f; отражения (24): min %.4f (поворот — 0, зеркало — 1: настоящая ручность)'
          % (max(flip_frac(M) for M in rot), min(flip_frac(M) for M in mir)), flush=True)
    # 2. бусты кристалла
    for ax in (1, 2, 3):
        for nb in (1, -1, 2):
            Db = boost(D, ax, nb); g = f(Db); ok = nz & (np.abs(g) > 1e-9)
            same = (np.sign(g[ok]) == np.sign(fv[ok])).mean()
            sh = ok & (tp <= np.quantile(tp, 0.1)); s2 = (np.sign(g[sh]) == np.sign(fv[sh])).mean()
            if ax == 1 or nb == 1: print('2. буст вдоль %s (%+d шаг): ручность сохранилась у %.3f связей (у самых коротких 10 %%: %.3f); 0.5 — метка зависит от системы отсчёта' % ('xyz'[ax - 1], nb, same, s2), flush=True)
    # 3. ручность против длины связи
    for a_, b_ in ((0, 0.35), (0.35, 0.6), (0.6, 0.9), (0.9, 9)):
        m = nz & (tp >= a_) & (tp < b_)
        if m.any(): print('3. связи τ ∈ [%.2f, %.2f): %d, левых %.3f' % (a_, b_, m.sum(), (fv[m] < 0).mean()), flush=True)
    # 4. ковариантная ручность: путь из 4 шагов по связям, знак det[d₁ d₂ d₃ d₄] (не меняется бустами, меняется зеркалом)
    rs = np.random.default_rng(1); nxt = [np.nonzero(L[i])[0] for i in range(len(X))]; paths = []
    for _ in range(int(os.environ.get('NPATH', '20000'))):
        e = rs.integers(len(X)); st = []
        for k in range(4):
            if len(nxt[e]) == 0: break
            e2 = nxt[e][rs.integers(len(nxt[e]))]; st.append(X[e2] - X[e]); e = e2
        if len(st) == 4: paths.append(np.array(st))
    P = np.array(paths); dt = np.linalg.det(P); ok = np.abs(dt) > 1e-9
    print('4. пути из 4 связей: %d (det ≠ 0: %.3f); левых (det < 0) %.4f' % (len(P), ok.mean(), (dt[ok] < 0).mean()), flush=True)
    for ax in (1, 2, 3):
        Pb = boost(P, ax, 1); db = np.linalg.det(Pb); print('   буст вдоль %s: знак det сохранился у %.4f' % ('xyz'[ax - 1], (np.sign(db[ok]) == np.sign(dt[ok])).mean()), flush=True)
    Pm = P.copy(); Pm[..., 1] *= -1; print('   зеркало x → −x: знак сменился у %.4f' % (np.sign(np.linalg.det(Pm)[ok]) != np.sign(dt[ok])).mean(), flush=True)

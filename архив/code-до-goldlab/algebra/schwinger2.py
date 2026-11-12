"""Модель Швингера, шаг 2 (кристалл): фермионное море = ЗНАК спектра SJ, а не сам спектр.
Шаг 1 (schwinger1.py) брал W₊ = положительную часть iΔ с весами λ — это бозонный вакуум. Для фермионов антикоммутатор — тождество
на модах, и море — проектор на моды с λ < 0 (отрицательные частоты): P₋ = Σ_{λ<0} v v†. Плюс вставка σF (−i·U′/ρ) — у компоненты Дирака
в поле она есть (в шаге 1 её не было).
Наблюдаемое: заряд моря на единицу длины δn(x) = ρ·L·δ diag P (норма мод в ромбе: |g_1D|² = |g_2D|²·ρL), против статического V(x).
Эталон: безмассовое море 1+1 отвечает локально, δn = −V/π (обе киральности; по −V/2π на каждую) — это и даёт бозону массу² = e²/π.
Отсечка мод: |λ| > λc = √n/(4π) (счёт Джонстона: столько мод, сколько их у непрерывной теории до шага дискретности), и без неё."""
import sys, os, math, time, numpy as np
sys.path.insert(0, '/home/claude/goldlab')
from goldlab import worlds as Wd, propagate as Pr
from goldlab.causal import causal
from goldlab.propagate import GridField, corner_phase_general
L = float(os.environ.get('LL', '14')); rho = float(os.environ.get('RHO', '4')); v0 = float(os.environ.get('V0', '0.05')); WID = float(os.environ.get('WID', '2.5'))
T0 = time.time()
w = Wd.gold11(rho, L); t, x, n = w.t, w.x, w.n
tg = np.arange(-L - 0.5, L + 0.51, 0.05); xg = np.arange(-L - 0.5, L + 0.51, 0.05); Tm, Xm = np.meshgrid(tg, xg, indexing='ij')
Vf = lambda xx: v0 * np.exp(-xx * xx / (2 * WID * WID)); dVf = lambda xx: -xx / (WID * WID) * Vf(xx)
C = causal(w.X); I, J = np.nonzero(C)
def K_of(vv, side, ins):
    Uf = GridField(tg, xg, vv * Vf(Xm)); Phi = np.zeros((n, n), complex)
    Phi[I, J] = 0.5 * np.exp(1j * corner_phase_general(Uf, t[I], x[I], t[J], x[J], side))
    B = 1j * ins * side * vv * dVf(x) / rho
    return np.linalg.solve((np.eye(n) - B[:, None] * Phi).T, Phi.T).T
lc = math.sqrt(n) / (4 * math.pi)
mid = np.abs(t) < L / 2; xs = np.unique(np.round(x[mid & (np.abs(x) < 3 * WID + 2)], 6))
print('n = %d, λc = %.2f' % (n, lc), flush=True)
for ins in (0.0, 1.0):
    tot = {}
    for side in (1, -1):
        D = {}
        for vv in (0.0, 1.0):
            K = K_of(vv, side, ins); lam, Vv = np.linalg.eigh(1j * (K - K.conj().T))
            for cut, nm in ((0.0, 'все'), (lc, 'отсечка')):
                sm, sp = lam < -cut, lam > cut
                D[(vv, nm)] = (np.einsum('ij,ij->i', Vv[:, sm], Vv[:, sm].conj()).real, np.einsum('ij,ij->i', Vv[:, sp], Vv[:, sp].conj()).real, sm.sum(), sp.sum())
        for nm in ('все', 'отсечка'):
            dm = (D[(1.0, nm)][0] - D[(0.0, nm)][0]) * rho * L; dp = (D[(1.0, nm)][1] - D[(0.0, nm)][1]) * rho * L
            rows = []
            for xv in xs:
                s = mid & (np.abs(x - xv) < 1e-6)
                if s.sum() >= 2: rows.append((xv, Vf(xv), dm[s].mean(), dp[s].mean()))
            R = np.array(rows); A = R[:, 1]; tot.setdefault(nm, 0); tot[nm] = tot[nm] + R
            for col, lab in ((2, 'δn(P₋)'), (3, 'δn(P₊)')):
                y = R[:, col]; k = (A @ y) / (A @ A); r = np.corrcoef(A, y)[0, 1]
                print('вставка %g, сторона %+d, %s (мод − %d, + %d): %s = %.4f·V (эталон ∓1/2π = ∓%.4f), форма %.3f   %.0f с' % (
                    ins, side, nm, D[(1.0, nm)][2], D[(1.0, nm)][3], lab, k, 1 / (2 * math.pi), r, time.time() - T0), flush=True)
    for nm, R in tot.items():
        A = R[:, 1] / 2; y = R[:, 2]; k = (A @ y) / (A @ A)
        print('   вставка %g, %s: сумма сторон δn(P₋) = %.4f·V (эталон ∓1/π = ∓%.4f), форма %.3f' % (ins, nm, k, 1 / math.pi, np.corrcoef(A, y)[0, 1]), flush=True)

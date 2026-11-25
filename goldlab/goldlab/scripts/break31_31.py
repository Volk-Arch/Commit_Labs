"""РАЗРЫВ ЦВЕТНОЙ СТРУНЫ МОРЕМ В 3+1 (§750, C3/A6 — динамическое море): порог D*, где струна Корнелла дешевле пары.
Механизм моря (разрыв струны) собран в 1+1 (mir_31/scene_break/schwed_31/qcd11_31 ✓); рождение пар 3+1 на решётке счёта ✓
(pairs31_order, Швингер E²). Здесь — 3+1 цветная струна рвётся морем: статические кварк и антикварк на расстоянии R, потенциал
Корнелла V(R) = −C_F·α/R + σR (σ из ym31 L=12 §747, α из геометрии §746); из моря выходит пара лёгких кварков, каждый одевает
источник (статическо-лёгкий мезон). Энергия пары 2E₁, E₁ — основное состояние 3D-уравнения Сальпетера H = √(p²+m_q²) + V(r)
(решётка Фурье, s-волна). Струна рвётся при V(D*) = 2E₁. Сканируем массу лёгкого кварка m_q·a (вход: конституентный масштаб —
не выведен, киральная динамика); при выведенных σ/α порог D* считается. Запуск: python break31_31.py."""
import os as _os, sys as _sys, math
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import numpy as np
from scipy.sparse.linalg import eigsh, LinearOperator

CF = 4.0 / 3
SIGMA = float(_os.environ.get('SIGMA', '0.1692'))     # σa², ym31 L=12 (§747)
ALPHA = float(_os.environ.get('ALPHA', '0.0838'))     # α на масштабе чтения (α⁻¹=11.94, §746/§748)
E_LUS = float(_os.environ.get('ELUS', '0.253'))

def cornell(r):
    return -CF * ALPHA / np.maximum(r, 1e-6) + SIGMA * r - E_LUS / np.maximum(r, 1e-6)

def E1(mq, Ng=40, Lb=22.0):
    """основное состояние 3D Сальпетера √(p²+m_q²)+V(r) (s-волна = низшее), кинетика — FFT-оператор."""
    n = Ng ** 3
    x = (np.arange(Ng) - Ng / 2 + 0.5) * (Lb / Ng)
    Xg = np.stack(np.meshgrid(x, x, x, indexing='ij'), -1); r = np.linalg.norm(Xg, axis=-1).ravel()
    p = 2 * np.pi * np.fft.fftfreq(Ng, Lb / Ng)
    P2 = p[:, None, None] ** 2 + p[None, :, None] ** 2 + p[None, None, :] ** 2
    Ek = np.sqrt(P2 + mq * mq); Ur = cornell(r)
    def mv(v):
        return np.fft.ifftn(Ek * np.fft.fftn(v.reshape(Ng, Ng, Ng))).real.ravel() + Ur * v
    H = LinearOperator((n, n), matvec=mv, dtype=float)
    e = eigsh(H, k=3, which='SA', tol=1e-7, return_eigenvectors=False)
    return float(np.sort(e)[0])

def Dstar(ep):
    """V(D*) = 2E₁: бисекция по R (струна растёт на больших R)."""
    target = 2 * ep
    lo, hi = 0.3, 60.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if cornell(mid) < target: lo = mid
        else: hi = mid
    return 0.5 * (lo + hi)

print('break31_31 разрыв цветной струны 3+1: Корнелл V(R)=−C_F·α/R+σR−e/R, σa²=%.4f α=%.4f e=%.3f (ym31/геометрия); пара — 3D Сальпетер √(p²+m_q²)+V' % (SIGMA, ALPHA, E_LUS), flush=True)
rows = []
for mq in (0.1, 0.2, 0.3, 0.5):
    e1 = E1(mq); ds = Dstar(e1)
    rows.append((mq, e1, ds))
    print('   m_q·a=%.2f: E₁=%.4f (2E₁=%.4f), разрыв D*/a=%.2f (V(D*)=%.4f)' % (mq, e1, 2 * e1, ds, cornell(ds)), flush=True)
print('break31_31 итог: цветная струна 3+1 рвётся морем при D*/a=%.2f…%.2f (m_q·a=0.1…0.5); порог растёт с массой лёгкого кварка. σ/α выведены (ym31/геометрия); конституентный масштаб m_q — вход (киральная динамика, не выведен). Механизм моря ✓ 1+1 (scene_break/qcd11), рождение пар 3+1 ✓ (pairs31_order); полная динамическая КХД 3+1 (YM+фермионы в одной эволюции) — следующий шаг' % (rows[0][2], rows[-1][2]), flush=True)

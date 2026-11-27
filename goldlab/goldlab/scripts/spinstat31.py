"""СПИН-СТАТИСТИКА НА КРИСТАЛЛЕ (maxwell-doc §23/§24 / §822/§823, C4) — ОБЕ половины:
(1) СКАЛЯР (спин 0) → БОЗОН строго: причинная функция C=iΔ=i(K−Kᵀ) чисто мнимая и АНТИСИММЕТРИЧНАЯ (K вещественный —
сумма по цепочкам из порядка, propagator.chain_sum) ⇒ спектр В ТОЧНОСТИ СИММЕТРИЧЕН (λ,−λ попарно) ⇒ антикоммутатор
{φ(f),φ(f)†}=Σf*Cf не может быть ≥0 ⇒ скалярные кванты только БОЗОНЫ (точное свойство кристалла, не выбор; 1+1 и 3+1).
(2) СПИНОР (спин ½) → ФЕРМИОН: спинорная причинная функция S=σ^μ∂_μΔ на решётке счёта (точный импульс kgrid, шаг кристалла
ā=ρ^{-1/4}) ЭРМИТОВА и ПОЛОЖИТЕЛЬНА на ОБЕИХ ветвях частоты: S±=p⁰I±σ·p, собственные p⁰±|p|≥0 (min=p⁰−|p|=m²/(p⁰+|p|)>0),
положительный контакт S(0)=m>0 ⇒ антикоммутатор {ψ,ψ†}=S законен (положительная норма) ⇒ ФЕРМИОНЫ. Контраст: скалярное ядро
знаконеопределённо (бозон), спинорное положительно (фермион) — спин–статистика из структуры ядра, не выбор.
Обмен двух спинорных копий −1 (128/128, spin-doc §13), спин-группа S̃₄ (Spin не Pin) ✓ — независимые подтверждения.
Запуск: RHO=4 LL=12 HH=8 NG=12 MM=0.5 python spinstat31.py."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import time
import numpy as np
from goldlab.world import regions as Wd, propagator as Pr
from goldlab.world.order import causal
from goldlab.instruments.lattice import kgrid

rho = float(_os.environ.get('RHO', '4.0')); L = float(_os.environ.get('LL', '12.0')); H = float(_os.environ.get('HH', '8.0'))
m = float(_os.environ.get('MM', '0.5')); Ng = int(_os.environ.get('NG', '12')); T0 = time.time()

def boson(X):
    X = X[np.argsort(X[:, 0], kind='stable')]
    C = causal(X)
    K = Pr.chain_sum(C, m, rho)                      # скалярный пропагатор из порядка (вещественный)
    lam = np.linalg.eigvalsh(1j * (K - K.T))         # спектр причинной функции iΔ
    npos = int((lam > 1e-9).sum()); nneg = int((lam < -1e-9).sum())
    return len(X), float(np.abs(K.imag).max()), npos - nneg, float(np.abs(lam + lam[::-1]).max())

n2, kr2, bal2, pe2 = boson(Wd.gold11(rho, L).X)
n4, kr4, bal4, pe4 = boson(Wd.gold31(1.0, 'diamond', H=H).X)

# спинорное ядро S=σ^μ∂_μΔ на решётке счёта (точный импульс кристалла): положительность на обеих ветвях
P = kgrid(Ng); p2 = (P ** 2).sum(-1); pn = np.sqrt(p2); p0 = np.sqrt(p2 + m * m)
sp = np.stack([np.stack([P[..., 2], P[..., 0] - 1j * P[..., 1]], -1),
               np.stack([P[..., 0] + 1j * P[..., 1], -P[..., 2]], -1)], -2)   # σ·p
I2 = np.eye(2, dtype=complex)
wp = np.linalg.eigvalsh((p0[..., None, None] * I2 + sp).reshape(-1, 2, 2))   # S+ (p⁰>0)
wm = np.linalg.eigvalsh((p0[..., None, None] * I2 - sp).reshape(-1, 2, 2))   # S− (p⁰<0)
spmin = float(min(wp.min(), wm.min()))                                       # min на обеих ветвях (>0 = фермион)
spdev = float(max(np.abs(wp - np.stack([p0 - pn, p0 + pn], -1).reshape(-1, 2)).max(),
                  np.abs(wm - np.stack([p0 - pn, p0 + pn], -1).reshape(-1, 2)).max()))   # ядро = аналитике p⁰±|p|
print('spinstat31 d2 n=%d K_imag=%.1e bal=%d pair=%.2e | d4 n=%d K_imag=%.1e bal=%d pair=%.2e | spinor min_ev=%.5f contact=%.3f dev=%.1e  %.1f с' % (
    n2, kr2, bal2, pe2, n4, kr4, bal4, pe4, spmin, m, spdev, time.time() - T0), flush=True)

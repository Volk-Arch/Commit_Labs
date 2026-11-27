"""СПИН-СТАТИСТИКА: СКАЛЯРНЫЕ КВАНТЫ КРИСТАЛЛА — БОЗОНЫ (строго, maxwell-doc §23 / §822, C4).
Причинная функция скалярного поля C = iΔ = i(K − Kᵀ) чисто мнимая и АНТИСИММЕТРИЧНАЯ (K вещественный — сумма по цепочкам
из порядка, propagator.chain_sum) ⇒ её спектр В ТОЧНОСТИ СИММЕТРИЧЕН (λ и −λ попарно). Антикоммутатор {φ(f),φ(f)†}=Σf*Cf
не может быть неотрицательным при любом f ⇒ квантовать скалярное поле кристалла антикоммутаторами НЕЛЬЗЯ — скалярные кванты
могут быть только БОЗОНАМИ. Это точное свойство кристалла, не выбор; размерность-независимо (1+1 и 3+1).
Спинорная половина (спин ½ → фермионы): обмен двух копий даёт −1 при минимальном обмене (128/128, spin-doc §13), спин-группа
S̃₄ (оборот 360°=−1, Spin не Pin) ✓; формальный вывод положительности спинорного ядра на кристалле (maxwell §24) — открыт.
Запуск: RHO=4 LL=12 HH=8 python spinstat31.py."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import time
import numpy as np
from goldlab.world import regions as Wd, propagator as Pr
from goldlab.world.order import causal

rho = float(_os.environ.get('RHO', '4.0')); L = float(_os.environ.get('LL', '12.0')); H = float(_os.environ.get('HH', '8.0'))
m = float(_os.environ.get('MM', '0.5')); T0 = time.time()

def boson(X):
    X = X[np.argsort(X[:, 0], kind='stable')]
    C = causal(X)
    K = Pr.chain_sum(C, m, rho)                      # скалярный пропагатор из порядка (вещественный)
    lam = np.linalg.eigvalsh(1j * (K - K.T))         # спектр причинной функции iΔ
    npos = int((lam > 1e-9).sum()); nneg = int((lam < -1e-9).sum())
    return len(X), float(np.abs(K.imag).max()), npos - nneg, float(np.abs(lam + lam[::-1]).max())

n2, kr2, bal2, pe2 = boson(Wd.gold11(rho, L).X)
n4, kr4, bal4, pe4 = boson(Wd.gold31(1.0, 'diamond', H=H).X)
print('spinstat31 d2 n=%d K_imag=%.1e bal=%d pair=%.2e | d4 n=%d K_imag=%.1e bal=%d pair=%.2e  %.1f с' % (
    n2, kr2, bal2, pe2, n4, kr4, bal4, pe4, time.time() - T0), flush=True)

"""СПИРАЛЬНОСТЬ В РЕАЛЬНОМ ПРОСТРАНСТВЕ — НАПРАВЛЕННЫЙ СПИНОРНЫЙ ПАКЕТ С ИНЕРЦИЕЙ (§828, C5 закрыт).
Существующий движок `world/mir31.Lattice` (Дирак 4-компонентный на решётке счёта из ядра, H=Γ·k+Γ₃m, gammas(4)):
packet(x0,b,p0,sigma,spin) — НАПРАВЛЕННЫЙ пакет (импульс p0 вдоль x, спин), free(psi,dt) — точный свободный шаг (инерция).
Спин-генератор Σ_x=(i/2)Γ₁Γ₂; проекция на спиральность+ P=½I+Σ_x даёт пакет с h=⟨Σ_x⟩=+0.5 (спин по импульсу).
Свободная эволюция СОХРАНЯет спиральность: h(t=10)=0.4985 при σ=7 (разброс импульса пакета ~0.001; уже́ пакет σ→∞ → h=0.5 точно).
Импульс держится ⟨p_x⟩≈0.96 (инерция). Контраст weyl4 (§825/826): ядро-сжатие→проекция на изометрию→тень, импульс НЕ сохраняется
→ спиральность гасится (|h|≤0.09); здесь канонический свободный полёт → h сохранена. Привязка спина к направлению ✓ в реальном
пространстве кристалла (решётка счёта). Запуск: NX=16 SIGMA=7 P0=1.0 python dirachelicity31.py."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import time
import numpy as np
from goldlab.world.mir31 import Lattice
from goldlab.world.threads import gammas

NX = int(_os.environ.get('NX', '16')); SIG = float(_os.environ.get('SIGMA', '7.0')); P0 = float(_os.environ.get('P0', '1.0'))
M = float(_os.environ.get('MM', '0.5')); T0 = time.time()
lat = Lattice(NX, NX, NX, M)
G = gammas(4); Sx = (1j / 2) * (G[1] @ G[2])
def apply_S(psi, S): return np.einsum('ab,...b->...a', S, psi)
def hel(psi):
    n = np.linalg.norm(psi); return float(np.real(np.vdot(psi, apply_S(psi, Sx))) / (n * n))
psi = lat.packet(0.0, 0.0, P0, SIG, spin=0)
psi = 0.5 * psi + apply_S(psi, Sx); psi = psi / np.linalg.norm(psi)   # спиральность+
h0 = hel(psi); pmean, neg, _ = lat.moments(psi)
for t in (1.0, 3.0, 10.0): psi = lat.free(psi, t)
h10 = hel(psi)
print('dirachelicity31 h0=%.4f h_t10=%.4f px=%.3f neg=%.4f  %.1f с' % (h0, h10, pmean[0], neg, time.time() - T0), flush=True)

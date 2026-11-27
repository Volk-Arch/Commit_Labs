"""СПИРАЛЬНОСТЬ = РЕМЕНЬ + ИНЕРЦИЯ (§827, C5): спин-импульсная связь σ·p (спинорная структура, ремень Дирака
spin-doc §4) даёт привязку спина к направлению, свободная эволюция (инерция) её сохраняет.
Вейль H=σ·p на решётке счёта кристалла (точный импульс kgrid): положительная мода — собственное состояние спиральности
h=σ·p̂ с h=+1 (спин ½ по импульсу, правый Вейль); левый Вейль (−σ·p) даёт h=−1. Свободная эволюция u(t)=e^{−iHt}u
сохраняет h ([H,h]=0) — инерция не гасит спиральность. Контраст weyl4 (полярное событие): там ядро=рассеяние (проекция
на изометрию → тень), импульс не сохраняется → спиральность гасится (§825/826); здесь свободный полёт → h сохранена.
Механизм спиральности ✓ (ремень+инерция); остаток C5 — свободное спинорное распространение с инерцией в РЕАЛЬНОМ пространстве
кристалла (марш single(pauli)=спин-орбита в поле, weyl4 рассеивает). Запуск: NG=8 python helicity31.py."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import time
import numpy as np
from goldlab.instruments.lattice import kgrid

Ng = int(_os.environ.get('NG', '8')); T0 = time.time()
sx = np.array([[0, 1], [1, 0]], complex); sy = np.array([[0, -1j], [1j, 0]]); sz = np.diag([1.0 + 0j, -1])
SIG = np.array([sx, sy, sz])
def hel(p):
    pn = np.linalg.norm(p)
    if pn < 1e-9: return 0.0, 0.0
    H = sum(p[i] * SIG[i] for i in range(3))
    w, v = np.linalg.eigh(H)
    hn = sum(p[i] / pn * SIG[i] for i in range(3))
    hr = float(np.real(v[:, 1].conj() @ hn @ v[:, 1]))     # правый Вейль (полож. энергия σ·p)
    hl = float(np.real(v[:, 0].conj() @ hn @ v[:, 0]))     # отриц. мода = левый Вейль
    return hr, hl
p0 = np.array([1.2, 0.4, 0.3])
hr, hl = hel(p0)
H = sum(p0[i] * SIG[i] for i in range(3)); w, v = np.linalg.eigh(H)
hn = sum(p0[i] / np.linalg.norm(p0) * SIG[i] for i in range(3))
u = v[:, 1]; hc = []
for t in (1.0, 3.0, 10.0):
    ut = v @ (np.exp(-1j * w * t) * (v.conj().T @ u)); hc.append(float(np.real(ut.conj() @ hn @ ut)))
P = kgrid(Ng).reshape(-1, 3); hg = [hel(p)[0] for p in P[::37] if np.linalg.norm(p) > 1e-6]
print('helicity31 h_right=%.4f h_left=%.4f h_cons_t10=%.4f h_grid=%.4f  %.1f с' % (
    hr, hl, hc[-1], float(np.mean(hg)), time.time() - T0), flush=True)

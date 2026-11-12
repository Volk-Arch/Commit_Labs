"""§413: почему поворот — 1 + F шагов итератора. (а) Спинорная алгебра SO(10) (пять битов тени): парная масса ψᵀ C Γ^(r) ψ на 16; F (сколько битов у пары различны) против числа
плоскостей, которые форма связи задевает нечётно. (б) Порядок: какие растяжения сохраняют «раньше» (кусок 3+1): всё ×τ, одна плоскость ×τ, одна ось ×τ.
Вывод проверяется: F = число плоскостей, не задетых формой связи; локально растянуть одну плоскость нельзя — «раньше» ломается; остаётся только общий шаг итератора с точным весом τ⁻¹⁰ на событие."""
import os, sys, itertools, numpy as np
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(_D, '..', '..'))
from goldlab.world.core import crystal, precedes, r_for_density
tau = (1 + 5 ** .5) / 2
sx = np.array([[0, 1], [1, 0]], complex); sy = np.array([[0, -1j], [1j, 0]]); sz = np.diag([1, -1]).astype(complex); I2 = np.eye(2)
def kron(*a):
    r = np.eye(1)
    for x in a: r = np.kron(r, x)
    return r
G = [m for j in range(5) for m in (kron(*[sz] * j, sx, *[I2] * (4 - j)), kron(*[sz] * j, sy, *[I2] * (4 - j)))]   # плоскость j — оси 2j, 2j+1
G11 = np.eye(32, dtype=complex)
for g in G: G11 = G11 @ g
G11 *= 1j ** 5; bits = [tuple((n >> (4 - j)) & 1 for j in range(5)) for n in range(32)]; S16 = [i for i in range(32) if G11[i, i].real > 0]
C = G[1] @ G[3] @ G[5] @ G[7] @ G[9]
if __name__ == '__main__':
    print('(а) 16 состояний (нечётное число единиц); C — по одному Γ на плоскость')
    for r, name in ((1, '10 (дираковские массы)'), (3, '120'), (5, '126 (ν^cν^c)')):
        tab = {}
        for ax in itertools.combinations(range(10), r):
            M = C.copy()
            for a in ax: M = M @ G[a]
            p = sum(1 for q in range(5) if [a // 2 for a in ax].count(q) % 2)
            for i in S16:
                for k in S16:
                    if abs(M[i, k]) > 1e-9: F = sum(x != y for x, y in zip(bits[i], bits[k])); tab[(p, F)] = tab.get((p, F), 0) + 1
        print('   r = %d, %s: %s' % (r, name, '; '.join('задетых плоскостей %d → F = %d (%d)' % (p, F, n) for (p, F), n in sorted(tab.items()))))
    X = crystal([(0, 3)] + [(-2, 2)] * 3, r_for_density(1.0, 4)); Cr = precedes(X)
    print('(б) кусок 3+1: событий %d, упорядоченных пар %d' % (len(X), int(Cr.sum())))
    for nm, S in (('всё ×τ', np.full(4, tau)), ('плоскость (t, x¹) ×τ', np.array([tau, tau, 1, 1])), ('плоскость (x², x³) ×τ', np.array([1, 1, tau, tau])), ('ось x¹ ×τ', np.array([1, tau, 1, 1]))):
        print('   %-22s «раньше» изменилось у доли пар %.3f' % (nm, (precedes(X * S) != Cr).sum() / Cr.sum()))
    print('пары: готово')

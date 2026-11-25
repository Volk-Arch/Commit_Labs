#!/usr/bin/env python3
"""ЗАКОН КУЛОНА ИЗ СВЯЗЕЙ ЗОЛОТОГО КРИСТАЛЛА 3+1.
Максвелл в калибровке Лоренца: □A^μ = J^μ — каждая компонента распространяется тем же безмассовым пропагатором, что и
наш «свет». У Джонстона в 3+1 запаздывающая функция Грина на причинном множестве: K_R = √ρ/(2π√6) · L (L — матрица
связей: x и y связаны, если между ними нет событий). Неподвижный заряд q — трубка событий радиуса a вдоль оси времени,
ток на событие J = q/(ρ V_a). Потенциал A⁰(x) = Σ_y K_R(x, y) J(y) = (√ρ/(2π√6)) · q/(ρV_a) · (число связей x с трубкой).
Континуум (теорема о шаре): A⁰ = q/(4πr) при r > a ⇔ ожидаемое число связей n(r) = V_a √(6ρ)/(2r) — для посыпки.
Проверяем форму 1/r (r·n(r) = const) на золотом кристалле и посыпке Пуассона."""
import sys, math, numpy as np
sys.argv = sys.argv[:1]
from gold4 import points_in_box, r_for_density
rng = np.random.default_rng(1)
rho = float(__import__('os').environ.get('RHO', 1.5)); a = 1.2; RS = tuple(float(v) for v in __import__("os").environ.get("RS", "2,3,4,5.5,7.5").split(",")); NF = int(__import__('os').environ.get('NF', 50))
MG = float(__import__("os").environ.get("MG", 2.5)); TL = -(max(RS) + 2 + MG); S = max(RS) + MG
box = [(TL, 0.6), (-S, S), (-S, S), (-S, S)]
def links_count(P, fields):
    tube = P[(np.linalg.norm(P[:, 1:], axis=1) < a)]
    out = []
    for x in fields:
        d = x - P; past = (d[:, 0] > np.linalg.norm(d[:, 1:], axis=1) + 1e-12)
        Px = P[past]                                                     # всё прошлое x
        dy = x - tube; cand = tube[(dy[:, 0] > np.linalg.norm(dy[:, 1:], axis=1) + 1e-12)]
        n = 0
        for y in cand:
            e = Px - y; mid = e[:, 0] > np.linalg.norm(e[:, 1:], axis=1) + 1e-12   # y ≺ z ≺ x
            n += not mid.any()
        out.append(n)
    return np.array(out)
def pick_fields(P, r):
    rr = np.linalg.norm(P[:, 1:], axis=1)
    idx = np.nonzero((np.abs(P[:, 0]) < 0.3) & (np.abs(rr - r) < 0.25))[0]
    return P[rng.choice(idx, min(NF, len(idx)), replace=False)]
G = points_in_box(box, r_for_density(rho))
vol = np.prod([h - l for l, h in box]); Q = rng.uniform([l for l, _ in box], [h for _, h in box], size=(rng.poisson(rho * vol), 4))
Va = 4 * math.pi / 3 * a ** 3
print(f'ρ = {rho}, трубка a = {a}: золотых точек {len(G)} (плотность {len(G) / vol:.3f}), посыпка {len(Q)}; на точку поля {NF}')
for name, P in (('золотой', G), ('посыпка', Q)):
    rows = []
    for r in RS:
        F = pick_fields(P, r); n = links_count(P, F)
        rr = np.linalg.norm(F[:, 1:], axis=1).mean()
        rows.append((rr, n.mean(), n.std() / math.sqrt(len(n))))
        sys.stdout.flush()
    pred = [Va * math.sqrt(6 * rho) / (2 * r) for r, _, _ in rows]
    print(f'{name}: r      ' + ' '.join(f'{r:7.2f}' for r, _, _ in rows))
    print(f'   связей n(r)  ' + ' '.join(f'{m:7.2f}' for _, m, _ in rows) + '   ± ' + ' '.join(f'{e:.2f}' for _, _, e in rows))
    print(f'   r·n(r)       ' + ' '.join(f'{r * m:7.2f}' for r, m, _ in rows) + f'   (Кулон: постоянно; посыпка-формула {Va * math.sqrt(6 * rho) / 2:.2f})')
    lr = np.log([r for r, _, _ in rows]); ln = np.log([max(m, 1e-9) for _, m, _ in rows])
    print(f'   наклон log n / log r = {np.polyfit(lr, ln, 1)[0]:.3f} (Кулон −1)')

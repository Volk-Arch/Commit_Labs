"""C0 (журнал `track31-doc` §229): две проверки слоёв глубины, пока не забыли.
(1) Самоподобие. Растяжение мира ×τ сжимает тень в τ раз: слой k (|y′| < r_k) должен переходить в слой k + 1. В толстом секторе (решётка без края) это точная симметрия; в тонком — край куба
алфавита {0, ±τ⁻¹, ±1, ±τ}: ×τ выводит ±τ за куб. Проверка: какая доля меток слоя k + 1 — образы меток слоя k при y → y/τ (обратное растяжение), и наоборот.
(2) Канал массы. Дираковская масса семейства одной 16 — голоморфная свёртка z_Lᵀ (1 ⊗ U)† z_R через тонкое зарядовое сопряжение U с ε = +1 (`cliffC_31`, §203, §225). Сингулярные числа
матрицы 4 × 4 на нулях каждого слоя (слои 0…3, 3 — точка); единица — канал полностью открыт."""
import os, sys, itertools, numpy as np, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(_D, 'layermix_31.py'), encoding='utf-8').read(); src = src[:src.index("Zs = {0: (Z0, n)}")]
g = {'__file__': os.path.join(_D, 'layermix_31.py'), '__name__': 'lm'}; exec(compile(src, 'layermix_31.py', 'exec'), g)
I, c, cp, y2, r, TAU, n, d, G, Z0, layer_zeros = g['I'], g['c'], g['cp'], g['y2'], g['r'], g['TAU'], g['n'], g['d'], g['G'], g['Z0'], g['layer_zeros']
vals = np.round(c, 9); idx = {v: i for i, v in enumerate(vals)}; key = {tuple(v): i for i, v in enumerate(I)}
def img(lab, f):                                                                              # образ метки при y → f·y (по осям); None, если вне алфавита/окна
    out = []
    for a in lab:
        v = round(f * c[a], 9)
        if v not in idx: return None
        out.append(idx[v])
    return key.get(tuple(out))
lay = {k: np.where(y2 < r * r * TAU ** (-2 * k) - 1e-12)[0] for k in range(5)}
print('(1) самоподобие слоёв (y → y/τ — образ глубже на слой в тени):')
for k in range(4):
    up = [img(I[l], 1 / TAU) for l in lay[k]]; inside = [u for u in up if u is not None]
    inn = sum(1 for u in inside if u in set(lay[k + 1])); back = [img(I[l], TAU) for l in lay[k + 1]]; okb = sum(1 for u in back if u is not None and u in set(lay[k]))
    print('  слой %d (%d меток) → y/τ: в алфавите %d, из них в слое %d — %d (слой %d: %d меток); обратно y·τ: %d из %d меток слоя %d попадают в слой %d'
          % (k, len(lay[k]), len(inside), k + 1, inn, k + 1, len(lay[k + 1]), okb, len(lay[k + 1]), k + 1, k))
g7 = np.eye(d, dtype=complex)
for x in G: g7 = g7 @ x
g7 = g7 / np.sqrt((g7 @ g7)[0, 0])
U = None
for rr in range(7):
    for S in itertools.combinations(range(6), rr):
        M = np.eye(d, dtype=complex)
        for i in S: M = M @ G[i]
        if all(np.allclose(M @ a.conj() @ M.conj().T, a) for a in G): U = M; break
    if U is not None: break
print('(2) канал дираковской массы z_Lᵀ(1 ⊗ U)† z_R на нулях слоя (сингулярные числа):')
for k in range(4):
    Z = Z0 if k == 0 else layer_zeros(k)[0]
    Zr = Z.reshape(n, d, -1); ch = la.eigvalsh(np.einsum('lam,ab,lbn->mn', Zr.conj(), g7, Zr))
    e, W = la.eigh(np.einsum('lam,ab,lbn->mn', Zr.conj(), g7, Zr)); Zr = np.einsum('lam,mn->lan', Zr, W)
    ZL = Zr[:, :, e < 0]; ZR = Zr[:, :, e > 0]
    Mlr = np.einsum('lam,ab,lbn->mn', ZL, U.conj().T, ZR); Mll = np.einsum('lam,ab,lbn->mn', ZL, U.conj().T, ZL)
    print('  слой %d: L–R %s | L–L %s' % (k, ' '.join('%.3f' % s for s in la.svdvals(Mlr)), ' '.join('%.3f' % s for s in la.svdvals(Mll))))
print('проверки слоёв: готово')

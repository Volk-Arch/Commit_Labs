"""М5 (журнал `track31-doc` §233): одинаковы ли лестницы у лептонов и кварков, у верха и низа. Масса — канал на нулях всего мира с профилем остановок слоя (полюс, §230).
Структуры (§212–213): вектор (10) — U†; лептон/кварк — вставка J = Σ_j iΓ_{2j}Γ_{2j+1}/2 (тонкая, B − L): канал U†J; верх/низ — толстая 2-форма (вне тонкого сектора: одинакова на всех слоях).
Если на каждом слое канал с J — тот же канал, умноженный на одно и то же j (3/2 у лептона, −1/2 у кварков), лестницы лептонов и кварков совпадают, а смешивания из слоёв не будет."""
import os, sys, numpy as np, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(_D, 'mass1_31.py'), encoding='utf-8').read(); src = src[:src.index("print('радиус окна тонких")]
g = {'__file__': os.path.join(_D, 'mass1_31.py'), '__name__': 'm1'}; exec(compile(src, 'mass1_31.py', 'exec'), g)
full_zeros, split, U, G, d, n, y2, r, TAU = g['full_zeros'], g['split'], g['U'], g['G'], g['d'], g['n'], g['y2'], g['r'], g['TAU']
J = sum(1j * G[2 * j] @ G[2 * j + 1] / 2 for j in range(3))
Z0 = full_zeros(); ZL, ZR = split(Z0)
jL = la.eigvalsh(np.einsum('lam,ab,lbn->mn', ZL.conj(), J, ZL)); jR = la.eigvalsh(np.einsum('lam,ab,lbn->mn', ZR.conj(), J, ZR))
print('J на нулях: L %s | R %s' % (' '.join('%+.3f' % x for x in jL), ' '.join('%+.3f' % x for x in jR)))
for k in range(4):
    prof = np.clip(r * r * TAU ** (-2 * k) - y2, 0, None)
    A = np.einsum('lam,l,ab,lbn->mn', ZL, prof, U.conj().T, ZR); B = np.einsum('lam,l,ab,lbn->mn', ZL, prof, U.conj().T @ J, ZR)
    # J-собственные компоненты: B = A·(j на правых нулях)? — сравнение: сингулярные числа A и B и «отношение» B A⁺
    sA = la.svdvals(A); sB = la.svdvals(B); X = B @ la.pinv(A); ev = la.eigvals(X)
    print('слой %d: канал вектора %s | канал с J %s | собств. B·A⁻¹ (j на слое): %s' % (k, ' '.join('%.3e' % x for x in sA), ' '.join('%.3e' % x for x in sB), ' '.join('%+.3f' % x.real for x in np.sort_complex(ev))))
print('М5: готово')

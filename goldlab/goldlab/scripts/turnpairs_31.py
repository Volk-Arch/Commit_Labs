"""§303: ступень и сорта чистым счётом событий (язык порядка, без моря и конденсатов).
Поворот — два соседних события цепочки (до и после) на нити толстой оси. Бит — плоскость тени (две оси): цвет — тонкие плоскости (y′₁y′₂), (y′₃y′₄), (y′₅y′₆),
слабые — толстые (x′₁x′₂), (x′₃x′₄). Где бит состояния пуст, событие должно лежать в глубокой копии: |тень в плоскости|² < r_k² = R²τ⁻²ᵏ; где занят — без условия.
Частота поворотов (∝ масса, §260) = доля пар соседних событий (и меток частицы), годных для поворота; ступень поколения = p(k)/p(k + 1) = τ^D.
Метка частицы на двух событиях: одна и та же (частица несёт метку) или независимая. Кусок 4 + 6: периодический аппроксимант 5/3 по каждой толстой оси, как `perstops_31`."""
import os, sys, numpy as np
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
from k10_31 import thin_set_r, r_of_rho
tau = (1 + 5 ** .5) / 2; R0 = r_of_rho(0.24); R2 = R0 ** 2
_, c, cp, I, _ = thin_set_r(R0, k=6, rax=R0); Y = cp[I]; ypl = np.stack([(Y[:, 2 * j:2 * j + 2] ** 2).sum(1) for j in range(3)], 1); y2 = ypl.sum(1)
p, q = [int(v) for v in os.environ.get('PQ', '5/3').split('/')]; Lp = q + p * p / q
ax = sorted(set((round(a + b * p / q, 9), round(a - b * q / p, 9)) for a in range(-6 * int(Lp) - 10, 6 * int(Lp) + 10) for b in range(-6 * int(Lp) - 10, 6 * int(Lp) + 10)
                if 0 <= a + b * p / q < Lp - 1e-9 and abs(a - b * q / p) < R0))
x1 = np.array([v[0] for v in ax]); s1 = np.array([v[1] for v in ax]); na = len(ax)
I4 = np.array(np.meshgrid(*[np.arange(na)] * 4, indexing='ij')).reshape(4, -1).T; S = s1[I4]; S2 = (S ** 2).sum(1); keep = S2 < R2; I4, S, S2 = I4[keep], S[keep], S2[keep]
key = {tuple(r): n for n, r in enumerate(I4)}; order = np.argsort(x1)
pairs = []                                                              # соседние события на нити оси 0 (периодически)
for n, r in enumerate(I4):
    pos = list(order).index(r[0]); nxt = order[(pos + 1) % na]; m = key.get((nxt, r[1], r[2], r[3]))
    if m is not None: pairs.append((n, m))
pairs = np.array(pairs); A, B = pairs[:, 0], pairs[:, 1]
tpl = np.stack([S[:, 0] ** 2 + S[:, 1] ** 2, S[:, 2] ** 2 + S[:, 3] ** 2], 1)   # толстые плоскости события
print('кусок 4 + 6: точек на оси %d, событий %d, пар соседей на нити %d, меток %d' % (na, len(S), len(pairs), len(y2)))
# сорта: (пустые цветовые плоскости, пустые слабые плоскости) у состояний «до» и «после» (таблица битов: цвет | слабые)
def empty(bits): return [j for j in range(3) if bits[j] == '0'], [j for j in range(2) if bits[4 + j] == '0']
sorts = {'верх 100|10 → 110|00': ('100|10', '110|00'), 'низ 100|01 → 110|11': ('100|01', '110|11'),
         'электрон 111|01 → 000|11': ('111|01', '000|11'), 'ν 000|00 → 111|10': ('000|00', '111|10')}
def frac(k, sa, sb, same):
    rk2 = R2 * tau ** (-2 * k); (ca, wa), (cb, wb) = empty(sa), empty(sb)
    tA = np.all(tpl[A][:, wa] < rk2, 1) if wa else np.ones(len(A), bool); tB = np.all(tpl[B][:, wb] < rk2, 1) if wb else np.ones(len(B), bool)
    la = np.all(ypl[:, ca] < rk2, 1) if ca else np.ones(len(y2), bool); lb = np.all(ypl[:, cb] < rk2, 1) if cb else np.ones(len(y2), bool)
    num = den = 0.0
    for s in range(0, len(A), 2000):
        a, b = A[s:s + 2000], B[s:s + 2000]
        exA = y2[None, :] < (R2 - S2[a])[:, None]; exB = y2[None, :] < (R2 - S2[b])[:, None]     # метка есть у события (окно 10D)
        if same:
            ok = exA & exB; num += ((ok & la[None] & lb[None]).sum(1) * (tA[s:s + 2000] & tB[s:s + 2000])).sum(); den += ok.sum()
        else:
            fa = (exA & la[None]).sum(1) / np.maximum(exA.sum(1), 1); fb = (exB & lb[None]).sum(1) / np.maximum(exB.sum(1), 1)
            num += (fa * fb * tA[s:s + 2000] * tB[s:s + 2000]).sum(); den += len(a)
    return num / den
for same, nm in ((True, 'метка одна (частица несёт её)'), (False, 'метки независимые')):
    print('\n%s: ступени p(k)/p(k+1) в шагах τ (log_τ), k = 0→1, 1→2, 2→3' % nm)
    res = {}
    for sn, (sa, sb) in sorts.items():
        pk = np.array([frac(k, sa, sb, same) for k in range(4)]); st = np.log(pk[:-1] / pk[1:]) / np.log(tau); res[sn] = pk
        ca, wa = empty(sa); cb, wb = empty(sb)
        print('  %-26s пустых: цвет %d+%d, слабых %d+%d (правило D = %d) | ступени %s | доля при k = 0: %.3g' % (sn, len(ca), len(cb), len(wa), len(wb), 2 * (len(ca) + len(cb) + len(wa) + len(wb)),
              ' '.join('%.2f' % v for v in st), pk[0]))
    r = res['электрон 111|01 → 000|11'] / res['низ 100|01 → 110|11']
    print('  электрон/низ по долям (множитель при одной ступени): %s' % ' '.join('%.2f' % v for v in r))
print('\nповороты чистым счётом: готово')

"""М1 (журнал `track31-doc` §230): массы четырёх видов (слои глубины 0, 1, 2 и точка) правилом остановок, каждому — семейство своего слоя (§226–228), а не общий профиль (§211).
Остановки вида k — на глубоких событиях слоя k: метка ℓ с толстым 4-шаром радиуса √(r_k² − |y′_ℓ|²) ⇒ местная дираковская масса m(ℓ) = √(κρ_k(ℓ)) ∝ (r_k² − |y′_ℓ|²)₊ (правило фермиона §211).
Масса вида в первом порядке — канал дираковской массы на нулях слоя: сингулярные числа z_Lᵀ (diag m(ℓ) ⊗ U†) z_R (U — тонкое зарядовое сопряжение, ε = +1; §225, §229).
Для сравнения — прежнее правило §211 (общий профиль семейства всего мира). Точка: только начало y = 0, m = r_3². Полоса: RTHIN (радиус окна тонких; по умолчанию r(ρ* = 0.24))."""
import os, sys, itertools, numpy as np, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
from k10_31 import thin_set_r, r_of_rho
from worldgen31 import gammas
TAU = (1 + 5 ** 0.5) / 2; R0 = r_of_rho(0.24); RB = float(os.environ.get('RTHIN', R0))
r, c, cp, I, w = thin_set_r(RB, k=6, rax=R0); y2 = (cp[I] ** 2).sum(1); n = len(I)
G, _ = gammas(6); G = [np.array(g, complex) for g in G]; d = 8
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
def zeros_on(keep):
    ls = np.where(keep)[0]; m = len(ls); pos = {l: i for i, l in enumerate(ls)}; key = {tuple(I[l]): l for l in ls}
    if m * d > 9000: return None
    H = np.zeros((m * d, m * d), complex)
    for a in range(6):
        D = np.zeros((m, m)); seen = set()
        for l in ls:
            if l in seen: continue
            v = I[l]; ch = [key[tuple(list(v[:a]) + [s] + list(v[a + 1:]))] for s in range(len(c)) if tuple(list(v[:a]) + [s] + list(v[a + 1:])) in key]
            ch = sorted(ch, key=lambda q: c[I[q][a]]); seen.update(ch)
            for x, p in enumerate(ch):
                for zz, q in enumerate(ch):
                    if x != zz: D[pos[p], pos[q]] = (-1) ** (x - zz) / (x - zz)
        H += np.kron(1j * D, G[a])
    H = (H + H.conj().T) / 2; e, V = la.eigh(H); Zl = V[:, np.abs(e) < 1e-8]
    Zf = np.zeros((n, d, Zl.shape[1]), complex); Zf[ls] = Zl.reshape(m, d, -1); return Zf
def full_zeros():
    os.environ.setdefault('RTHIN', str(RB))
    s_ = open(os.path.join(_D, 'b7p_31.py'), encoding='utf-8').read(); s_ = s_[:s_.index("E0, _ = E_of")]
    g_ = {'__file__': os.path.join(_D, 'b7p_31.py'), '__name__': 'b7p'}; exec(compile(s_, 'b7p_31.py', 'exec'), g_)
    assert np.allclose(g_['c'][g_['I']], c[I]); Z = []
    for k_, B in g_['Bs'].items():
        e, V = la.eigh(g_['hb'][k_]); z = np.abs(e) < 1e-8
        if z.any(): Z.append(B @ V[:, z])
    return np.concatenate(Z, 1).reshape(n, d, -1)
def split(Zf):
    e, W = la.eigh(np.einsum('lam,ab,lbn->mn', Zf.conj(), g7, Zf)); Zr = np.einsum('lam,mn->lan', Zf, W); return Zr[:, :, e < 0], Zr[:, :, e > 0]
def chan(Zf, prof):
    ZL, ZR = split(Zf); return la.svdvals(np.einsum('lam,l,ab,lbn->mn', ZL, prof, U.conj().T, ZR))
print('радиус окна тонких r = %.3f (r² = %.3f; три тонких слоя при τ² < r² < τ⁴: %s), меток %d' % (r, r * r, TAU ** 2 < r * r < TAU ** 4, n), flush=True)
Z0 = full_zeros(); P0 = (np.abs(Z0) ** 2).sum((1, 2)); P0 /= P0.sum()
fam = {0: Z0}; k = 1
while True:
    keep = y2 < r * r * TAU ** (-2 * k) - 1e-12
    if keep.sum() <= 1: break
    fam[k] = zeros_on(keep); k += 1
kp = k                                                                                         # первый точечный слой
print('слоёв с тонкой структурой: %d (0…%d); точка — с k = %d' % (kp, kp - 1, kp), flush=True)
rows = []
for k in list(fam) + ['точка']:
    kk = kp if k == 'точка' else k; rk2 = r * r * TAU ** (-2 * kk)
    prof = np.clip(rk2 - y2, 0, None)
    if k == 'точка':
        m_new = rk2; Pk = (y2 < 1e-9).astype(float); sv = np.array([rk2])
    else:
        Zf = fam[k]; sv = chan(Zf, prof); m_new = sv.mean(); Pk = (np.abs(Zf) ** 2).sum((1, 2)); Pk /= Pk.sum()
    m_old = (P0 * prof).sum(); m_loc = (Pk * prof).sum(); sv0 = chan(Z0, prof); m_pole = sv0.mean()     # полюс Джонстона в первом порядке: канал на нулях ВСЕГО мира с профилем остановок слоя
    rows.append((k, m_new, m_loc, m_old, m_pole)); print('  вид %s: канал на нулях слоя %s (среднее %.4e); профиль слоя %.4e; §211 %.4e; ПОЛЮС (канал на нулях всего мира, остановки слоя) %s'
                                                 % (k, ' '.join('%.3e' % s for s in sv[:4]), m_new, m_loc, m_old, ' '.join('%.3e' % s for s in sv0)), flush=True)
b = rows[0]
print('отношения к виду 0 — канал: %s | профиль слоя: %s | §211: %s' % (' : '.join('%.3e' % (x[1] / b[1]) for x in rows), ' : '.join('%.3e' % (x[2] / b[2]) for x in rows), ' : '.join('%.3e' % (x[3] / b[3]) for x in rows)))
print('отношения ПОЛЮСА к виду 0: %s' % ' : '.join('%.3e' % (x[4] / b[4]) for x in rows))
print('отношения к виду 1 (если слой 0 — порядок обрезки): %s' % ' : '.join('%.3e' % (x[1] / rows[1][1]) for x in rows[1:]))
print('опыт (не мишень): верхние 1 : %.2e : %.2e; нижние 1 : %.2e : %.2e; лептоны 1 : %.2e : %.2e' % (1.27 / 172.6, 0.0022 / 172.6, 0.093 / 4.18, 0.0047 / 4.18, 0.10566 / 1.77686, 0.000511 / 1.77686))
print('М1: готово')

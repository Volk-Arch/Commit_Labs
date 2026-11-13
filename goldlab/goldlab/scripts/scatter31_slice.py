"""Рассеяние в 3+1 на самом кристалле (журнал track31-doc §509): фазы рассеяния — через сдвиг уровней в шаре со стенкой. Всё — из порядка, как атом §6: срез — антицепь,
моды — оператор «общее будущее» Q на срезе (k(λ) по символу), энергия моды √(k² + m²), расстояние до центра — из порядка (σ̂). Мишень — отталкивающий потенциал Юкавы
U = g·(e^{−μσ} − e^{−Λσ})/σ (закон поля — условие опыта). Фазы рассеяния δ_l входят в сдвиг уровней: число уровней ниже E с мишенью минус без неё, ΔN(E) ≈ −(1/π)Σ(2l+1)δ_l(E) —
сравниваем со сдвигом на 3D-сетке с тем же полем, стенкой и кинетикой (эталон). Совпадение ΔN(E) и сдвигов уровней = те же фазы рассеяния.
Запуск: python scatter31_slice.py   (RHO = 1, HH = 10 — полувысота мира, RR = 8 — радиус среза, TS = 2 — слой; MM = 1, G = 0.6, MU = 0.8, LAMG = 2; NLEV — уровней)."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from goldlab.instruments.slice import slice_build
from goldlab.physics.reference import grid_levels, grid_xyz
rho = float(os.environ.get('RHO', '1')); h = float(os.environ.get('HH', '10')); R = float(os.environ.get('RR', '8')); T = float(os.environ.get('TS', '2'))
m = float(os.environ.get('MM', '1')); gg = float(os.environ.get('G', '0.6')); mu = float(os.environ.get('MU', '0.8')); lamg = float(os.environ.get('LAMG', '2')); NL = int(os.environ.get('NLEV', '60'))
WORK = os.environ.get('GOLDLAB_WORK', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'work')); T0 = time.time()
B = slice_build(rho, h, R, T, cache=os.path.join(WORK, 'slice_rho%g_h%g_R%g_T%g.npz' % (rho, h, R, T)))
g = float(B['g']); lam = lamg / g; kk = B['kk']; V = B['V']; Kres = float(os.environ.get('KRES', B['Kres'])); inb = kk <= Kres; Vb = V[:, inb]; E = np.sqrt(kk[inb] ** 2 + m * m)
ic = int(B['ic']); sig = B['Dord'][:, ic]; sig = np.where(np.isfinite(sig), sig, np.nanmax(np.where(np.isfinite(sig), sig, np.nan))); rA = np.linalg.norm(B['XA'][:, 1:] - B['xc'][1:], axis=1); rh = B['rhA']
WW = float(os.environ.get('WALL', '5.0')); Rw = R - float(os.environ.get('WALLW', '1.0')); wall = np.where(rh > Rw, WW, 0.0)
law = lambda r: gg * (np.exp(-mu * r) - np.exp(-lam * r)) / np.maximum(r, 1e-9) + np.where(r < 1e-9, gg * (lam - mu), 0.0)
print('срез: %d событий в шаре %g, мод в полосе %d (K ≤ %.2f); мир %d событий, d̂ = %.3f   %.0f с' % (int(B['nA']), R, inb.sum(), Kres, int(B['n']), float(B['dh']), time.time() - T0), flush=True)
def levels(U): return np.linalg.eigvalsh(Vb.T @ (np.diag(U) @ Vb) + np.diag(E))
res = {}
for tag, U in (('из порядка (σ̂)', law(sig)), ('контроль: настоящее r', law(rA))):
    e0 = levels(wall)[:NL]; e1 = levels(wall + U)[:NL]; res[tag] = (e0, e1)
X3 = grid_xyz(); r3 = np.linalg.norm(X3, axis=-1); Ek = lambda P2: np.sqrt(P2 + m * m)
g0, _ = grid_levels(Ek, np.where(r3 > Rw, WW, 0.0), k=NL); g1, _ = grid_levels(Ek, law(r3) + np.where(r3 > Rw, WW, 0.0), k=NL)
print('эталон 3D-сетка готов   %.0f с' % (time.time() - T0), flush=True)
Es = np.linspace(m + 0.02, min(res['из порядка (σ̂)'][0][-1], g0[-1]) - 0.01, 12)
print('ΔN(E) — уровней ниже E с мишенью минус без неё (≈ −(1/π)Σ(2l+1)δ_l):')
print('   E − m   ' + '   '.join('%-22s' % k for k in list(res) + ['эталон 3D']))
for e in Es:
    row = [(np.sum(r[1] < e) - np.sum(r[0] < e)) for r in res.values()] + [np.sum(g1 < e) - np.sum(g0 < e)]
    print('   %6.3f   ' % (e - m) + '   '.join('%-22d' % v for v in row))
for tag, (e0, e1) in res.items():
    n = min(len(e0), len(g0)); d_s = e1[:n] - e0[:n]; d_g = g1[:n] - g0[:n]
    print('%s: средний сдвиг уровня %.4f (эталон %.4f); по первым 10 / 30 / %d уровням отношение сдвигов %.3f / %.3f / %.3f'
          % (tag, d_s.mean(), d_g.mean(), n, d_s[:10].sum() / d_g[:10].sum(), d_s[:30].sum() / d_g[:30].sum(), d_s.sum() / d_g.sum()))
print('свободные уровни: срез %s; сетка %s' % (' '.join('%.3f' % (v - m) for v in res['из порядка (σ̂)'][0][:6]), ' '.join('%.3f' % (v - m) for v in g0[:6])))
print('   %.0f с' % (time.time() - T0))

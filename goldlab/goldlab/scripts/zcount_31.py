"""Сколько семейств у события с толстой тенью x′ (журнал `track31-doc` §235). В настоящем 10D-кристалле тонкий мир события — метки с |y′|² < r_b² = R² − |x′|² (общий шар окна; §101,
`thin_set_r`), и он меняется от события к событию. До сих пор считали только x′ = 0 (5917 меток, 8 нулей, §192). Здесь — все различные тонкие миры (между соседними оболочками |y′|²):
число нулей оператора порядка и доля толстых событий с таким миром (|x′| равномерно в 4-шаре тени). Среднее число нулей на событие — «сколько семейств видит 4D-наблюдатель»."""
import os, sys, time, numpy as np, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D); T0 = time.time()
from k10_31 import thin_set_r, r_of_rho
from worldgen31 import gammas
R0 = r_of_rho(0.24); R2 = R0 * R0
_, c, cp, I, _ = thin_set_r(R0, k=6, rax=R0); y2 = (cp[I] ** 2).sum(1); n = len(I)
G, _ = gammas(6); G = [np.array(g, complex) for g in G]; d = 8
sh = sorted(set(np.round(y2, 9))); edges = sh + [R2]
def zeros_dense(keep):
    ls = np.where(keep)[0]; m = len(ls); pos = {l: i for i, l in enumerate(ls)}; key = {tuple(I[l]): l for l in ls}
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
    e = la.eigvalsh((H + H.conj().T) / 2); return int((np.abs(e) < 1e-8).sum()), np.sort(np.abs(e[np.abs(e) > 1e-8]))[:1]
def zeros_sectors(rb):
    import subprocess, json
    code = ("import os,sys,numpy as np,scipy.linalg as la; sys.path.insert(0,%r); os.environ['RTHIN']=%r\n" % (_D, repr(rb)) +
            "s_=open(os.path.join(%r,'b7p_31.py'),encoding='utf-8').read(); s_=s_[:s_.index('E0, _ = E_of')]\n" % _D +
            "g_={'__file__':os.path.join(%r,'b7p_31.py'),'__name__':'b7p'}; exec(compile(s_,'b7p_31.py','exec'),g_)\n" % _D +
            "z=0; gp=9\nfor k,h in g_['hb'].items():\n e=np.abs(la.eigvalsh(h)); z+=int((e<1e-8).sum()); gp=min(gp,e[e>1e-8].min())\nprint('RES',z,gp)")
    out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, env=dict(os.environ, RTHIN=repr(rb))).stdout
    line = [l for l in out.splitlines() if l.startswith('RES')][0].split(); return int(line[1]), np.array([float(line[2])])
rows = []
for i in range(len(sh)):
    lo, hi = edges[i], edges[i + 1]                                              # r_b² в (lo, hi]: метки с |y′|² ≤ lo
    keep = y2 < (lo + hi) / 2; m = int(keep.sum())
    if m * d <= 8000: nz, gp = zeros_dense(keep)
    else: nz, gp = zeros_sectors(float(np.sqrt((lo + hi) / 2)))
    # доля толстых событий: |x′|² = R² − r_b² ∈ [R² − hi, R² − lo), |x′| равномерно в 4-шаре радиуса R ⇒ P(|x′|² < u) = (u/R²)²
    u1, u2 = max(R2 - hi, 0), R2 - lo; frac = (u2 / R2) ** 2 - (u1 / R2) ** 2
    rows.append((lo, hi, m, nz, gp[0] if len(gp) else np.nan, frac))
    print('r_b² ∈ (%.3f, %.3f]: меток %5d, нулей %3d (семейств %.2f), щель %.3f, доля толстых событий %.4f   %.0f с' % (lo, hi, m, nz, nz / 8, gp[0] if len(gp) else np.nan, frac, time.time() - T0), flush=True)
W = sum(r_[5] for r_ in rows); avg = sum(r_[3] * r_[5] for r_ in rows) / W
print('среднее число нулей на толстое событие (с весом доли): %.3f ⇒ семейств %.3f; события с ровно 8 нулями — доля %.3f' % (avg, avg / 8, sum(r_[5] for r_ in rows if r_[3] == 8) / W))
print('миры: готово   %.0f с' % (time.time() - T0))

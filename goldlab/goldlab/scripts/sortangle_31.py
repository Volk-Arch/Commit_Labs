"""Сорта и угол поворота в картине «масса = частота поворотов» (журнал `track31-doc` §264; одним проходом, Ц6).
(1) Угол: прогулка уголками 1+1 (как `qwalk_31`, §260), повороты на вложенных окнах p_k = 0.5·τ^{−k}; угол θ от малого до π/2. Держится ли m = θ·p и лестница ×τ при любом θ —
    то есть входит ли угол только общим множителем.
(2) «Где поворачивать» и сорт: частота поворотов сорта s = вес его состояния в семействе на глубоких точках. Семейства 18 миров (кэш `transport_31`), состояния с определённым
    B − L (оператор J на 8-спиноре: лептон |J| = 3/2, кварк |J| = 1/2); вес по оболочкам и лестница 4 + 6 (правило Джонстона, как `ladder4_31`) по сортам.
    Ожидание по симметрии: двойная смена знака тонких координат в двух плоскостях переводит лептон в кварк и не меняет |y′| ⇒ веса по оболочкам равны.
(3) Сорт через угол: если сорта различаются только углом, отношение масс сортов одинаково во всех поколениях — сверка с опытом (юкавы при M_Z и массы при 2·10¹⁶ ГэВ, СМ).
(4) Поворот из двух частей: общая a (всем сортам) и заряженная b ∝ B − L (лептону −3b к кварку +b, клебш §243): m_d = |a + b|, m_e = |a − 3b|; какие β = b/a нужны по поколениям.
(5) Масштаб: массы в степенях τ от планковской массы (m·ℓ_P = θ·p; при θ ~ 1 — сколько τ надо)."""
import os, sys, time, numpy as np, scipy.linalg as la, scipy.sparse as sp
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D); T0 = time.time()
TAU = (1 + 5 ** 0.5) / 2
# ---------- (1) угол
def walk_op(theta):
    L = len(theta); c, s = np.cos(theta), np.sin(theta); rows, cols, vals = [], [], []
    for j in range(L):
        jp, jm = (j + 1) % L, (j - 1) % L
        rows += [jp, jp, L + jm, L + jm]; cols += [j, L + j, j, L + j]; vals += [c[j], -1j * s[j], -1j * s[j], c[j]]
    return sp.csr_matrix((vals, (rows, cols)), shape=(2 * L, 2 * L)).toarray()
def gap(theta): return float(np.abs(np.angle(np.linalg.eigvals(walk_op(theta)))).min())
L = 1000; j = np.arange(L); frac = (j * TAU) % 1.0
print('(1) угол поворота: кольцо %d, повороты на окнах p_k = 0.5·τ^{−k}, k = 0…4; масса — щель квазиэнергий' % L)
print('    θ      | m(k=0)/(θp)  m(k=4)/(θp) | отношения соседних масс (ожидание τ = 1.618)')
for th in (0.05, 0.3, 0.6, 0.9, 1.2, 1.4, 1.5, np.pi / 2):
    gs = np.array([gap(np.where(frac < 0.5 * TAU ** (-k), th, 0.0)) for k in range(5)]); ps = 0.5 * TAU ** (-np.arange(5))
    print('   %.3f  |   %.3f        %.3f     | %s   %.0f с' % (th, gs[0] / (th * ps[0]), gs[4] / (th * ps[4]), ' '.join('%.3f' % (gs[i] / gs[i + 1]) for i in range(4)), time.time() - T0), flush=True)
# ---------- (2) где поворачивать и сорт
from k10_31 import thin_set_r, r_of_rho
from worldgen31 import gammas
R0 = r_of_rho(0.24); R2 = R0 * R0; WK = os.path.join(_D, '..', '..', 'work')
_, c, cp, I, _ = thin_set_r(R0, k=6, rax=R0); n = len(I); y2 = (cp[I] ** 2).sum(1)
G, _ = gammas(6); G = [np.array(g, complex) for g in G]; d = 8
J = sum(1j * G[2 * a] @ G[2 * a + 1] / 2 for a in range(3)); G7 = np.eye(d, dtype=complex)
for g_ in G: G7 = G7 @ g_
G7 = G7 / np.sqrt(complex(np.trace(G7 @ G7) / d))
sh = sorted(set(np.round(y2, 9))); NW = len(sh); shell = np.array([sh.index(v) for v in np.round(y2, 9)])
print('(2) вес состояний семейства с определённым B − L по оболочкам меток (лептон |J| = 3/2, кварк |J| = 1/2):')
Wsort = np.zeros((NW, 2, NW)); worst = 0.0
for w in range(NW):
    P = np.load(os.path.join(WK, 'transport_w%02d_N1.npz' % w))['P']                      # (n, 8, 8): нули мира w по меткам
    FJ = np.einsum('lai,ab,lbj->ij', P.conj(), J, P); ev, EV = la.eigh(FJ); Q = np.einsum('lai,ij->laj', P, EV)
    F7 = np.einsum('lai,ab,lbj->ij', Q.conj(), G7, Q).diagonal().real
    wsh = np.array([[(np.abs(Q[shell == s, :, i]) ** 2).sum() for s in range(NW)] for i in range(8)])   # (8 состояний, оболочки)
    lep = np.abs(np.abs(ev) - 1.5) < 0.25; qu = np.abs(np.abs(ev) - 0.5) < 0.25
    if lep.sum() and qu.sum():
        Wsort[w, 0] = wsh[lep].mean(0); Wsort[w, 1] = wsh[qu].mean(0)
        dev = np.abs(wsh[lep][:, None, :] - wsh[qu][None, :, :]).max(); worst = max(worst, dev)
    if int((y2 < sh[w] + 1e-9).sum()) in (5917, 245, 13) or w == NW - 1:
        print('   мир %2d (меток %4d): J семейства %s; Γ₇ %s; наибольшая разница весов по оболочкам лептон − кварк %.1e' %
              (w, int((y2 < sh[w] + 1e-9).sum()), ' '.join('%+.3f' % x for x in ev), ' '.join('%+.0f' % x for x in F7),
               np.abs(wsh[lep][:, None, :] - wsh[qu][None, :, :]).max() if lep.sum() and qu.sum() else np.nan), flush=True)
print('   по всем мирам: наибольшая разница весов лептон − кварк на оболочке %.1e' % worst, flush=True)
def world_of(rb2): return max([i for i in range(NW) if sh[i] < rb2], default=-1)
def ladder(Wv, D=4, K=3, nr=4000):
    rr = (np.arange(nr) + 0.5) / nr * R0; out = []
    for k in range(K):
        rk2 = R2 * TAU ** (-2 * k); tot = 0.0
        for r in rr:
            w = world_of(R2 - r * r); t = rk2 - r * r
            if w < 0 or t <= 0: continue
            tot += r ** (D - 1) * sum(Wv[w][s] for s in range(NW) if sh[s] < t)
        out.append(tot)
    return np.array(out) / out[0]
lL = ladder(Wsort[:, 0]); lQ = ladder(Wsort[:, 1])
print('   лестница 4 + 6 (частота = вес на глубоких 10D-точках): лептон %s; кварк %s' % (' : '.join('%.2e' % x for x in lL), ' : '.join('%.2e' % x for x in lQ)), flush=True)
# ---------- (3)–(4) опыт
EXP = {'M_Z (юкавы СМ)': dict(d=(1.54e-5, 3.06e-4, 1.630e-2), e=(2.77713e-6, 5.85042e-4, 9.9378e-3), u=(7.04e-6, 3.56e-3, 0.967)),
       '2·10¹⁶ ГэВ (СМ, 2 петли)': dict(d=(1.0773e-3, 20.4323e-3, 0.9321), e=(0.4413e-3, 93.116e-3, 1.6109), u=(0.4565e-3, 0.2225, 70.5188))}
print('(3) сорт через угол ⇒ отношения сортов одинаковы во всех поколениях (1, 2, 3):')
for nm, E in EXP.items():
    d_, e_, u_ = map(np.array, (E['d'], E['e'], E['u']))
    print('   %s: верх/низ %s; лептон/низ %s' % (nm, ' '.join('%.3g' % x for x in u_ / d_), ' '.join('%.3g' % x for x in e_ / d_)))
print('(4) поворот из двух частей a + b·(B − L): m_d = |a + b|, m_e = |a − 3b|; β = b/a (оба корня) и a по поколениям 1, 2, 3:')
for nm, E in EXP.items():
    d_, e_ = np.array(E['d']), np.array(E['e']); r = e_ / d_
    b1 = (1 - r) / (3 + r); b2 = (1 + r) / (3 - r); a1 = d_ / np.abs(1 + b1)
    print('   %s: β малый %s (отношения соседних %s); β второй %s; a %s (шаги ×%s)' % (nm, ' '.join('%+.3f' % x for x in b1), ' '.join('%+.2f' % (b1[i] / b1[i + 1]) for i in range(2)),
          ' '.join('%+.3f' % x for x in b2), ' '.join('%.2e' % x for x in a1), ', '.join('%.0f' % (a1[i + 1] / a1[i]) for i in range(2))))
# ---------- (5) масштаб
MPL = 1.22089e19; mass = dict(t=172.4, b=4.18, c=1.273, tau=1.77693, mu=0.1056584, s=0.0935, d=0.0047, u=0.00216, e=0.000510999)
print('(5) масса в степенях τ от планковской (m/M_P = τ^{−n}; n = ln(M_P/m)/ln τ):')
print('   ' + '; '.join('%s %.1f' % (k, np.log(MPL / v) / np.log(TAU)) for k, v in sorted(mass.items(), key=lambda kv: -kv[1])))
print('   шаг поколений в степенях τ: верх %.1f, %.1f; низ %.1f, %.1f; лептоны %.1f, %.1f; объём 10D-окна на уровень — τ¹⁰' %
      tuple(np.log(x) / np.log(TAU) for x in (mass['t'] / mass['c'], mass['c'] / mass['u'], mass['b'] / mass['s'], mass['s'] / mass['d'], mass['tau'] / mass['mu'], mass['mu'] / mass['e'])))
print('сорта и угол: готово   %.0f с' % (time.time() - T0))

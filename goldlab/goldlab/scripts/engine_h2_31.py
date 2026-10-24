"""Движок мира, опыт 3 (Е3): молекула H₂ из двух ГОТОВЫХ атомов (журнал `track31-doc` §52).
Предмет «водород 1s» берётся из хранилища движка (не пересобирается), ставится дважды — в узлы 0 и R (сдвиг на R узлов вдоль x) — и из этих двух готовых
кусков собирается молекула по Гайтлеру–Лондону: Ψ = a(1)b(2) ± b(1)a(2). Все интегралы — на той же решётке, теми же правилами движка
(кинетика, поле заряда G бесконечной решётки, отталкивание электронов и ядер — тем же полем; у ТОЧЕЧНЫХ ядер на расстоянии в несколько шагов G(R) решётки звенит ±2% (чёт/нечет R, жёсткий край зоны), поэтому ядра — через κ/R (печатается и сырой вариант); отталкивание электронов κ·a²∗G∗b² свёрткой):
  S = ⟨a|b⟩, C = ⟨a|−κG_B|a⟩, X = ⟨a|−κG_A|b⟩, J = κ⟨a²|G|b²⟩, K = κ⟨ab|G|ab⟩;
  E± = [2E₁s + 2C + J + κG(R) ± (2S(E₁sS + X) + K + κG(R)S²)] / (1 ± S²).
Эталоны: непрерывный Гайтлер–Лондон (Сугиура: D_e = 3.14 эВ при R_e = 1.64 a₀) — тот же метод, не решётка; точное значение (Колос–Вольневич) 4.75 эВ при 1.401 a₀ — ориентир того,
сколько теряет «перенос готовых атомов без деформации».
Контроль тем же прибором на одном электроне: H₂⁺ — та же сборка из двух готовых атомов (ЛКАО: (E₁s + (C + X)/(1+S) …)) против точного решения той же решётки
(собственное состояние электрона в поле двух ядер, eigsh); непрерывные: ЛКАО 1.76 эВ при 2.49 a₀, точное 2.79 эВ при 2.00 a₀."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab import engine31 as E
from scipy.special import expi
from scipy.sparse.linalg import eigsh, LinearOperator

HA_EV = 27.211386

def hl_continuum(R):
    """непрерывный Гайтлер–Лондон, атомные единицы (Хартри), формулы Сугиуры."""
    S = math.exp(-R) * (1 + R + R * R / 3); Sp = math.exp(R) * (1 - R + R * R / 3)
    j = 1 / R - math.exp(-2 * R) * (1 + 1 / R); k = math.exp(-R) * (1 + R)
    J = 1 / R - math.exp(-2 * R) * (1 / R + 11 / 8 + 3 * R / 4 + R * R / 6)
    K = 0.2 * (-math.exp(-2 * R) * (-25 / 8 + 23 * R / 4 + 3 * R * R + R ** 3 / 3) + 6 / R * (S * S * (0.5772156649 + math.log(R)) + Sp * Sp * expi(-4 * R) - 2 * S * Sp * expi(-2 * R)))
    D = -1.0 - 2 * j + J + 1 / R; Ex = 2 * S * (-0.5 * S - k) + K + S * S / R
    return (D + Ex) / (1 + S * S) + 1.0, (D - Ex) / (1 - S * S) + 1.0          # энергия связи относительно 2E_H (Хартри): синглет, триплет

def h2p_lcao_continuum(R):
    S = math.exp(-R) * (1 + R + R * R / 3); j = 1 / R - math.exp(-2 * R) * (1 + 1 / R); k = math.exp(-R) * (1 + R)
    return (-j - k) / (1 + S) + 1 / R

if __name__ == '__main__':
    T0 = time.time(); N = int(os.environ.get('NE', '80')); m = 1.0; kap = float(os.environ.get('KAP', '0.25')); a0 = 1 / (m * kap); Ha = m * kap ** 2
    if N == 80:
        U, obj = E.load('Hlev', N, m, kap); built = False
        if U is None: U, obj = E.build_states(N, m, kap, k=5); built = True
        a = U[..., 0].copy(); E1 = obj['E'][0]
    else:
        a, obj = E.load('H1s', N, m, kap); built = False
        if a is None: a, obj = E.build_hydrogen(N, m, kap); built = True
        E1 = obj['E']
    a = a / np.linalg.norm(a); a *= np.sign(a.sum())
    W = E.World(N, m, kap); G = W.G; Gq = np.fft.fftn(G).real          # свёртка с G окна (минимальные образы): заряды локальны, образов нет
    conv = lambda rho: np.fft.ifftn(np.fft.fftn(rho) * Gq).real
    VA = W.V_nucleus(); phiA2 = conv(a * a)
    print('предмет «%s»: %s (N = %d, a₀ = %.0fā, отпечаток %s); E₁s = %.6f = %.5f Ha (непрерывный −0.5)   %.0f с'
          % (obj['kind'], 'собран сейчас' if built else 'взят готовым (собран %s)' % obj['made'], N, a0, obj['fp'], E1, E1 / Ha, time.time() - T0), flush=True)
    Rs = [int(x) for x in os.environ.get('RS', '4,5,6,7,8,9,10,12,14,16').split(',')]
    rows = []
    for R in Rs:
        b = np.roll(a, R, axis=0); VB = W.V_nucleus((R, 0, 0)); GR = float(G[R, 0, 0])
        S = float((a * b).sum()); C = float((a * VB * a).sum()); X = float((a * VA * b).sum())
        J = kap * float((phiA2 * b * b).sum()); ab = a * b; K = kap * float((conv(ab) * ab).sum())
        D = 2 * E1 + 2 * C + J + kap * GR; Ex = 2 * S * (E1 * S + X) + K + kap * GR * S * S
        Es = ((D + Ex) / (1 + S * S) - 2 * E1) / Ha; Et = ((D - Ex) / (1 - S * S) - 2 * E1) / Ha
        Ep = ((C + X) / (1 + S) + kap * GR) / Ha                  # H₂⁺ из двух готовых: ⟨a+b|h|a+b⟩/⟨a+b|a+b⟩ − E₁s + отталкивание ядер
        dn = (a0 / R - kap * GR / Ha)                             # замена κG(R) точечных ядер на κ/R (энергия входит аддитивно: E = E_эл + κG(R))
        hs, ht = hl_continuum(R / a0); rows.append((R, Es + dn, Et + dn, Ep + dn, Es))
        print('R = %2dā = %.2f a₀: S = %.4f; κG(R)·R/κ = %.4f (рябь точечного заряда на решётке); H₂ по Гайтлеру–Лондону из готовых атомов — синглет %+.5f Ha, триплет %+.5f Ha '
              '(ядра через κ/R; через κG(R): синглет %+.5f); непрерывный ГЛ: %+.5f / %+.5f; H₂⁺ ЛКАО из готовых %+.5f Ha (непрерывная ЛКАО %+.5f)   %.0f с'
              % (R, R / a0, S, GR * R, Es + dn, Et + dn, Es, hs, ht, Ep + dn, h2p_lcao_continuum(R / a0), time.time() - T0), flush=True)
    # минимум синглета: парабола по трём соседним узлам
    i = int(np.argmin([r[1] for r in rows]))
    if 0 < i < len(rows) - 1 and rows[i + 1][0] - rows[i][0] == rows[i][0] - rows[i - 1][0]:
        h = rows[i][0] - rows[i - 1][0]; y0, y1, y2 = rows[i - 1][1], rows[i][1], rows[i + 1][1]; den = y0 - 2 * y1 + y2
        Rm = rows[i][0] + 0.5 * h * (y0 - y2) / den; Em = y1 - (y0 - y2) ** 2 / (8 * den)
    else: Rm, Em = rows[i][0], rows[i][1]
    from scipy.optimize import minimize_scalar
    rc = minimize_scalar(lambda r: hl_continuum(r)[0], bounds=(1.0, 3.0), method='bounded')
    print('H₂, Гайтлер–Лондон из двух готовых атомов на решётке (ядра через κ/R): минимум R_e = %.2f a₀, D_e = %.4f Ha = %.2f эВ; непрерывный ГЛ (Сугиура): R_e = %.2f a₀, D_e = %.4f Ha = %.2f эВ '
          '(к нему %.3f); точное H₂ (Колос–Вольневич): 1.401 a₀, 0.1745 Ha = 4.75 эВ   %.0f с'
          % (Rm / a0, -Em, -Em * HA_EV, rc.x, -rc.fun, -rc.fun * HA_EV, Em / rc.fun, time.time() - T0), flush=True)
    # контроль тем же прибором на одном электроне: H₂⁺ — точное решение той же решётки против сборки из готовых
    if os.environ.get('H2P', '1') == '1':
        out = []
        for R in [int(x) for x in os.environ.get('RP', '6,8,10,12').split(',')]:
            V = W.V_nucleus() + W.V_nucleus((R, 0, 0)); Hf = W.H(V); v0 = (a + np.roll(a, R, axis=0)).ravel()
            w, _ = eigsh(LinearOperator((N ** 3,) * 2, matvec=lambda v: Hf(v).real, dtype=float), k=1, which='SA', tol=1e-9, v0=v0)
            ex = (float(w[0]) - E1) / Ha + a0 / R; lc = [r[3] for r in rows if r[0] == R]; lc = lc[0] if lc else float('nan')
            out.append((R, ex, lc))
            print('H₂⁺ (ядра через κ/R), R = %.2f a₀: точное на той же решётке %+.5f Ha, сборка из двух готовых (ЛКАО) %+.5f Ha — сборка берёт %.0f%% связи   %.0f с'
                  % (R / a0, ex, lc, 100 * lc / ex if ex < 0 else float('nan'), time.time() - T0), flush=True)
        print('H₂⁺ непрерывный ориентир: точное −0.1026 Ha при 2.00 a₀ и −0.0776 при 3.00 a₀, ЛКАО −0.0538 и −0.0591 (ЛКАО берёт 52% и 76%); ядра везде через κ/R', flush=True)
    print('правила движка в этом опыте: %s; добавлено опытом — положение второго ядра (R), форма волновой функции Гайтлера–Лондона (выбор метода)' % '; '.join('[%s] %s' % (k, n) for n, w, k, r in E.RULES if k != 'опыт'), flush=True)

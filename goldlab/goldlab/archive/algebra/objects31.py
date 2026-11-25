"""П3: многоэлектронные предметы песочницы — гелий и молекула H₂, собранные один раз в среднем поле (журнал `track31-doc` §85).
Те же правила, что у движка: решётка 80³, a₀ = 4ā, поле ядра и электронов — один оператор G; два электрона в одной орбитали (синглет), отталкивание — среднее поле
(для двух электронов в синглете это и есть Хартри — Фок). Эталоны: гелий — Хартри — Фок −2.8617 Ha (непрерывный); H₂ при R = 1.5 a₀ — энергия связи против двух атомов той же решётки."""
import os, sys, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab import sandbox as S, engine31 as E

if __name__ == '__main__':
    Ha = 0.25 ** 2
    sc = S.Scene(80, 1.0, 0.25); sc.hartree = True; sc.add('гелий', (0, 0, 0)); W = sc.W
    psi = sc.electrons[0]['psi'].real; rho = psi ** 2; Hf = W.H(W.V_nucleus(Z=2.0)); h = float(np.vdot(psi.ravel(), Hf(psi.ravel().astype(complex))).real); J = float((rho * sc.Vee(rho)).sum())
    EHe = (2 * h + J) / Ha
    print('гелий (среднее поле, синглет = Хартри — Фок): E = %.4f Ha против −2.8617 (непрерывный ХФ): %.2f %%; опыт −2.9037 (остаток — корреляция)' % (EHe, 100 * (EHe / -2.8617 - 1)), flush=True)
    sc2 = S.Scene(80, 1.0, 0.25); sc2.hartree = True; sc2.add('молекула H₂', (0, 0, 0))
    psi = sc2.electrons[0]['psi'].real; rho = psi ** 2; V = W.V_nucleus((-3, 0, 0)) + W.V_nucleus((3, 0, 0)); Hf = W.H(V); h = float(np.vdot(psi.ravel(), Hf(psi.ravel().astype(complex))).real); J = float((rho * sc2.Vee(rho)).sum())
    Vnn = 0.25 * W.G[6, 0, 0]; EH2 = (2 * h + J + Vnn) / Ha
    U, obj = E.load('Hlev', 80, 1.0, 0.25); EH = obj['E'][0] / Ha
    print('молекула H₂ (среднее поле) при R = 1.5 a₀: E = %.4f Ha; два атома той же решётки 2E(H) = %.4f Ha ⇒ энергия связи %.3f эВ (ХФ в непрерывном ~3.6 эВ, опыт 4.75 эВ)'
          % (EH2, 2 * EH, (2 * EH - EH2) * 27.2114), flush=True)

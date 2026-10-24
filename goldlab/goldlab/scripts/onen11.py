"""Трек 1+1, хвост: поправка 1/N к конденсату — откуда «0.16 против 1» (журнал `dirac-doc` §70; машина `gap_chain`: срез, счёт, RPA).
Бозонизация: при конечном N конденсат в мире размера L ∝ L^{−1/N} — наклон δc/c по ln L равен −1/N (Коулмен). Механизм — колебания фазы конденсата (пион):
δc/c = −½⟨θ²⟩, ⟨θ²⟩ = Σ_k 1/(2ω_k f² L) → (1/2πf²) ln L, а жёсткость фазы f² = N/4π ⇒ наклон −1/(4πf²)·… = −1/N.
Что считаем на кристалле (кольцо не нужно — открытый срез, как в `gap11`):
 1. жёсткость f² — по Гелл-Ману — Оуксу — Реннеру: m_π² f² = m|⟨ψ̄ψ⟩| при малой m (RPA и щель), предел ā → 0 против 1/4π;
 2. прямую поправку RPA (квазибозоны, ⟨a†a⟩ = ΣYY*) — наклон по ln L (отклик через среднее поле при m = 0 плохо обусловлен: нулевая мода поворота);
 3. ту же сумму Σ1/(2ωf²L) в непрерывном при тех же L (ω = 2πn/L, плавное обрезание) — насколько эти L далеки от асимптотики."""
import os, sys, math, time, numpy as np
_HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [_HERE, os.path.abspath(os.path.join(_HERE, '..', '..'))]
os.environ.setdefault('H0V', 'slac')
import gap_chain as G

def rpa_fluct_full(H0, D, sig, Pi, xs):
    """как gap_chain.rpa_fluct, но возвращает и полную матрицу δρ (для отклика через среднее поле)."""
    src = open(os.path.join(_HERE, 'gap_chain.py'), encoding='utf-8').read(); code = src[src.index('def rpa_fluct'):src.index('def rpa_dispersion')]
    code = code.replace('def rpa_fluct(', 'def _rf(').replace("    return loc[mid].sum() / w_[mid].sum(), np.array(used)", "    return loc[mid].sum() / w_[mid].sum(), np.array(used), drho")
    ns = dict(G.__dict__); exec(code, ns); return ns['_rf'](H0, D, sig, Pi, xs)

if __name__ == '__main__':
    T0 = time.time(); sig = math.pi
    for a, n in [tuple(map(float, s.split(':'))) for s in os.environ.get('GOR', '0.4:32,0.3:48,0.2:64').split(',')]:
        n = int(n); xs = np.arange(n) * a; D = G.vlin_dof(np.r_[xs, xs], xs); fs = []
        for m in (0.01, 0.02):
            H0 = G.h0_count(xs, m); Pi, *_ = G.gap_h(H0, D, sig, G.sign_h(G.h0_count(xs, m + 0.6))[0]); c = G.condensate2(Pi, xs); w, _ = G.rpa_h(H0, D, sig, Pi, k=2)
            fs.append(m * abs(c) / w[0] ** 2)
        f0 = 2 * fs[0] - fs[1]
        print('жёсткость (ГОР): ā = %.2f, L = %.1f: f² = %.4f (m = 0.01), %.4f (m = 0.02) → m → 0: %.4f; бозонизация 1/4π = %.4f; 1/(4πf²) = %.3f   %.0f с'
              % (a, n * a, fs[0], fs[1], f0, 1 / (4 * math.pi), 1 / (4 * math.pi * f0), time.time() - T0), flush=True)
    a = float(os.environ.get('A', '0.4')); eps = 0.02; rows = []
    for n in [int(v) for v in os.environ.get('NS', '16,24,32,48').split(',')]:
        xs = np.arange(n) * a; H0 = G.h0_count(xs, 0.0); D = G.vlin_dof(np.r_[xs, xs], xs)
        Pi, *_ = G.gap_h(H0, D, sig, G.sign_h(G.h0_count(xs, 0.6))[0]); c = G.condensate2(Pi, xs)
        d, w = G.rpa_fluct(H0, D, sig, Pi, xs); lo = np.sort(w)[:4]; rows.append((n * a, d / c))
        print('L = %.1f: δc/c·N — прямая поправка RPA (квазибозоны) %+.4f; низшие пары мод ω %s (пион: ω = k)   %.0f с' % (n * a, d / c, ' '.join('%.3f' % v for v in lo), time.time() - T0), flush=True)
    r = np.array(rows); lg = np.log(r[:, 0])
    print('== наклоны по ln L: прямое %s (бозонизация −1 в асимптотике)' % ' '.join('%.3f' % v for v in np.diff(r[:, 1]) / np.diff(lg)), flush=True)
    f2 = 1 / (4 * math.pi); out = []
    for Lam in (0.5, 1.0):
        Ls = np.r_[r[:, 0], 100.0, 300.0]; y = [-np.sum(np.exp(-2 * math.pi * np.arange(1, 200000) / L / Lam) / (2 * math.pi * np.arange(1, 200000) * f2)) / 2 for L in Ls]
        out.append('обрезание %.1f: %s' % (Lam, ' '.join('%.2f' % v for v in np.diff(y) / np.diff(np.log(Ls)))))
    print('== непрерывное, жёсткость 1/4π, те же L (+ L = 100, 300): наклоны %s — асимптотика −1 достигается только при L ≳ 10²' % '; '.join(out), flush=True)

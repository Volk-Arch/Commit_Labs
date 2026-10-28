"""Ц3 (журнал `track31-doc` §261): масса из остановок только на глубоких событиях в 3+1 на кристалле — действующая машина Джонстона (связи + остановки, `propagate.johnston31_respond`),
как dirac-doc §50 в 1+1, но в 3+1. Глубокие события слоя k — те, чья 4D-тень в шаре радиуса r·τ^{−k} (вложенный кристалл того же закона: crystal(box, r·τ^{−k}) ⊂ crystal(box, r)).
Остановка с весом b = −m²/ρ только на них. Частота покоя — наклон фазы среднего поля в ядре мира по времени (пинок на начальном срезе), рост — наклон логарифма модуля.
Ожидание (скаляр Джонстона): ω_k² = m²·(доля глубоких событий) ⇒ ω_k = m·τ^{−2k} (доля τ^{−4k}). Известная трудность: правило связи + остановки в 3+1 «разгоняется» (dirac-doc §40–41)."""
import sys, math, time, numpy as np
sys.path.insert(0, '/home/claude/goldlab')
from goldlab import worlds as Wd
from goldlab.core import crystal
TAU = (1 + 5 ** 0.5) / 2; T0 = time.time(); rho = 1.0; m = 1.0; H, Rc, Rs = 14.0, 5.0, 3.0
W = Wd.gold31(rho, 'cylinder', H=H, Rc=Rc, Rs=Rs); X = W.X; X = X[np.argsort(X[:, 0], kind='stable')]; n = len(X)
r = Wd.r_for_density31(rho); box = [(-0.6, H + 0.1)] + [(-Rc, Rc)] * 3
key = {tuple(np.round(p, 6)): i for i, p in enumerate(X)}
deep = []
for k in range(4):
    P = crystal(box, r * TAU ** (-k)); idx = [key[tuple(np.round(p, 6))] for p in P if tuple(np.round(p, 6)) in key]; mk = np.zeros(n, bool); mk[idx] = True; deep.append(mk)
print('событий %d; глубоких по слоям: %s (доли %s; τ^{−4k}: %s)   %.0f с' % (n, ' '.join(str(d.sum()) for d in deep), ' '.join('%.4f' % (d.sum() / n) for d in deep),
      ' '.join('%.4f' % TAU ** (-4 * k) for k in range(4)), time.time() - T0), flush=True)
dt = X[:, None, 0] - X[None, :, 0]; U = dt * dt - ((X[:, None, 1:] - X[None, :, 1:]) ** 2).sum(2); C = (dt > 0) & (U > 1e-12); del dt, U
Cf = C.astype(np.float32); Nn = Cf @ Cf; Lk = C & (Nn < 0.5); del Cf, Nn
J_, I_ = np.nonzero(Lk); del Lk, C                                                          # I_ → J_ (прошлое → будущее)
order = np.argsort(J_, kind='stable'); I_, J_ = I_[order], J_[order]; starts = np.searchsorted(J_, np.arange(n + 1)); coef = math.sqrt(rho) / (2 * math.pi * math.sqrt(6))
print('связей %d   %.0f с' % (len(I_), time.time() - T0), flush=True)
t = X[:, 0]; rr = np.linalg.norm(X[:, 1:], axis=1); prof = np.exp(-0.45 * rr); f0 = np.where(t < 0.45, prof, 0).astype(complex)
def respond(b):
    phi = np.zeros(n, complex); src = f0.copy()
    for j in range(n):
        s0, s1 = starts[j], starts[j + 1]
        if s1 > s0: phi[j] = coef * src[I_[s0:s1]].sum()
        src[j] += b[j] * phi[j]
    return phi
def freq(phi):
    ed = np.arange(0, H + 1e-9, 0.5); kk = np.digitize(t, ed) - 1; core = rr < Rc - 1.5; ok = (kk >= 0) & (kk < len(ed) - 1) & core
    z = np.bincount(kk[ok], (prof * phi)[ok].real, minlength=len(ed) - 1) + 1j * np.bincount(kk[ok], (prof * phi)[ok].imag, minlength=len(ed) - 1)
    tc = 0.5 * (ed[1:] + ed[:-1]); s = (tc > 2.5) & (tc < H - 1.5) & (np.abs(z) > 0)
    ph = np.unwrap(np.angle(z[s])); w_ = -np.polyfit(tc[s], ph, 1)[0]; g_ = np.polyfit(tc[s], np.log(np.abs(z[s])), 1)[0]; return w_, g_
w0, g0 = freq(respond(np.zeros(n))); print('без остановок: частота %.3f, рост %+.3f' % (w0, g0), flush=True)
wa, ga = freq(respond(np.full(n, -m * m / rho))); print('остановки везде (m = %.1f): частота %.3f, рост %+.3f' % (m, wa, ga), flush=True)
res = []
for k in range(4):
    b = np.where(deep[k], -m * m / rho, 0.0); w_, g_ = freq(respond(b)); res.append(w_)
    print('остановки только на глубоких слоя %d (доля %.4f): частота %.3f, рост %+.3f; ожидание скаляра m·√доля = %.3f, линейное m·доля = %.3f   %.0f с' %
          (k, deep[k].mean(), w_, g_, m * math.sqrt(deep[k].mean()), m * deep[k].mean(), time.time() - T0), flush=True)
print('отношения частот соседних слоёв: %s (τ² = %.3f, τ⁴ = %.3f)' % (' '.join('%.3f' % (res[i] / res[i + 1]) for i in range(3)), TAU ** 2, TAU ** 4))
print('остановки 3+1: готово   %.0f с' % (time.time() - T0))

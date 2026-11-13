"""Лёгкие кварки, эталон в равновременной форме (Барс — Грин / Калашникова — Нефедьев, КХД₂ при большом N, кулоновская калибровка).
Тот же «срез времени», что у наших машин пар, — поэтому видно, ЧЕГО не хватает паре «без пар» у лёгких кварков:
  (1) вакуум: киральный угол φ_p из уравнения щели  p cos φ_p − m sin φ_p = (γ/2) ⨍ dk sin(φ_p − φ_k)/(p − k)²  (свободный: tg φ = p/m);
      энергия одетого кварка E_p = m cos φ_p + p sin φ_p + (γ/2) ⨍ dk cos(φ_p − φ_k)/(p − k)²;
  (2) мезон с прямой φ₊ и обратной φ₋ амплитудой (пара «назад во времени»):
      (2E_p ∓ M) φ± = γ ⨍ dk/(p − k)² [C φ±(k) − S φ∓(k)],  C = cos²((φ_p − φ_k)/2), S = sin²(...).
⨍ — конечная часть Адамара; на равномерной сетке  ⨍ f/(k − p)² = h Σ_{j≠i} f_j/(k_j − p_i)² − (π²/3h) f_i  (+ хвосты за краем сетки).
Единицы: γ = 1; у т’Хоофта (thooft_ref) g² = 2γ, т.е. g = √2 (сверено: натяжение πγ|r| = (π/2)g²|r| и конденсат Житницкого −N·g/√12 = −0.408 N).
Режимы (сверка, что именно нужно кристаллу): FULL — всё; NOBACK — φ₋ = 0 (одетый вакуум, без пар в мезоне); FREEVAC — свободный φ (вакуум без
конденсата) + φ₋; NOPAIR — свободный φ и φ₋ = 0 (наша пара «без пар» с самоэнергией)."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import os, math, numpy as np
from scipy.optimize import root

def grid(P=40.0, h=0.05):
    p = np.arange(-P, P + h / 2, h); D = p[None, :] - p[:, None]; np.fill_diagonal(D, 1.0); A = h / D ** 2; np.fill_diagonal(A, -math.pi ** 2 / (3 * h)); return p, h, A

def gap(m, p, h, A, gam=1.0, phi0=None):
    P = p[-1]
    def F(phi):
        dphi = phi[:, None] - phi[None, :]
        fp = (A * np.sin(dphi)).sum(1) - np.cos(phi) / (P - p + h / 2) + np.cos(phi) / (P + p + h / 2)
        return p * np.cos(phi) - m * np.sin(phi) - 0.5 * gam * fp
    if phi0 is None: phi0 = np.arctan(p / max(m, 0.3))
    s = root(F, phi0, method='hybr', options={'xtol': 1e-11}); return s.x, np.abs(F(s.x)).max()

def energy(m, phi, p, h, A, gam=1.0):
    P = p[-1]; dphi = phi[:, None] - phi[None, :]
    fp = (A * np.cos(dphi)).sum(1) + np.sin(phi) / (P - p + h / 2) - np.sin(phi) / (P + p + h / 2)
    return m * np.cos(phi) + p * np.sin(phi) + 0.5 * gam * fp

def mesons(m, phi, p, h, A, gam=1.0, back=True, k=3):
    E = energy(m, phi, p, h, A, gam); dphi = phi[:, None] - phi[None, :]; C = np.cos(dphi / 2) ** 2; S = np.sin(dphi / 2) ** 2
    H = np.diag(2 * E) - gam * A * C; Q = gam * A * S
    if not back:
        w = np.linalg.eigvalsh(0.5 * (H + H.T)); return np.sort(w)[:k], None
    n = len(p); Mx = np.block([[H, Q], [-Q, -H]]); w, V = np.linalg.eig(Mx)
    out = []
    for j in np.argsort(w.real):
        if w[j].real < -1e-6 or abs(w[j].imag) > 1e-6: continue
        a, b = V[:n, j].real, V[n:, j].real; nrm = (a * a - b * b).sum()
        if nrm <= 0 and abs(w[j].real) > 1e-4: continue      # нулевая мода (голдстоун при m = 0) имеет норму 0 — её берём
        out.append((w[j].real, math.sqrt((b * b).sum() / (a * a).sum())))
        if len(out) >= k: break
    return np.array([o[0] for o in out]), np.array([o[1] for o in out])

if __name__ == '__main__':
    sys = _sys; sys.path.insert(0, _HERE)
    from goldlab.physics.reference import thooft
    P = float(os.environ.get('PMAX', '40')); h = float(os.environ.get('H', '0.05')); p, h, A = grid(P, h)
    print('сетка |p| ≤ %g, шаг %g (%d точек); единицы γ = 1, у т’Хоофта g = √2' % (P, h, len(p)), flush=True)
    print('m/g | т’Хоофт M₀/g | ПОЛНОЕ (вакуум + φ₋) | без φ₋ (одетый вакуум) | свободный вакуум + φ₋ | «без пар» (свободный вакуум, без φ₋) | |φ₋|/|φ₊| | конденсат ⟨ψ̄ψ⟩/N·√γ | M²/(m g)')
    phi_prev = None; G = math.sqrt(2.0)
    for mg in [float(v) for v in os.environ.get('MS', '0,0.1,0.25,0.5,1,2.5').split(',')]:
        m = math.sqrt(2.0) * mg; th = thooft(mg)[0] if mg > 0 else 0.0
        phi, res = gap(m, p, h, A, phi0=phi_prev); phi_prev = phi
        Mf, rf = mesons(m, phi, p, h, A); Mnb, _ = mesons(m, phi, p, h, A, back=False)
        phi_free = np.arctan2(p, m) if m > 0 else np.sign(p) * math.pi / 2
        Mfv, _ = mesons(m, phi_free, p, h, A); Mnp, _ = mesons(m, phi_free, p, h, A, back=False)
        cond = -(np.cos(phi) - (np.cos(phi_free) if m > 0 else 0)).sum() * h / (2 * math.pi)
        print('%.2f | %.4f | %.4f | %.4f | %s | %s | %.3f | %+.4f | %s   (невязка щели %.0e)' % (mg, th, Mf[0] / G, Mnb[0] / G,
              '%.4f' % (Mfv[0] / G) if len(Mfv) else '—', '%.4f' % (Mnp[0] / G), rf[0], cond, '%.3f' % ((Mf[0] / G) ** 2 / mg) if mg > 0 else '—', res), flush=True)

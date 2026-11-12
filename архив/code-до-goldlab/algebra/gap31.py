"""Трек 3+1, блок 6: лёгкие кварки — уравнение щели и мезоны в покое на узлах счёта (журнал `track31-doc` §10). Машина 1+1 (gap11, chiral11) без изменений:
  кинетика — Дирак α·p + βm с точным импульсом решётки счёта (синк: k во всей зоне |k_i| < π/ā, без двойников);
  взаимодействие — конфайнмент (−Δ)⁻² того же оператора: Ṽ(q) = 8πσ/q⁴ (q ≠ 0), цвет — C_F = 4/3 (лестница, большое N_c в смысле Хартри — Фока);
  вакуум — Π = sign(h), h = h₀ + Σ, Σ(p) = (C_F/2)∫Ṽ(p − q)Π(q) (свёртка — Фурье по периодической решётке); расходящаяся часть Σ ∝ Π(p) (бесконечная масса
  одиночного кварка — конфайнмент) с Π коммутирует и знак моря не меняет;
  мезоны в покое — TDHF по импульсам: пинок iγ5 (псевдоскаляр) или 1 (скаляр), частоты отклика = массы (низшая псевдоскалярная — пион; при m = 0 → 0, Голдстоун).
Единицы — шаг ā = 1 (решётка счёта); σ задаёт масштаб: сравнение при разных a√σ (непрерывный предел — a√σ → 0)."""
import os, math, time, numpy as np

g0 = np.eye(4, dtype=complex); beta = np.diag([1, 1, -1, -1]).astype(complex)
sx = np.array([[0, 1], [1, 0]], complex); sy = np.array([[0, -1j], [1j, 0]]); sz = np.array([[1, 0], [0, -1]], complex); z2 = np.zeros((2, 2))
alph = [np.block([[z2, s], [s, z2]]) for s in (sx, sy, sz)]; g5 = np.block([[z2, np.eye(2)], [np.eye(2), z2]]).astype(complex)

def setup(Ng, sig, m):
    p = 2 * np.pi * np.fft.fftfreq(Ng, 1.0); P = np.stack(np.meshgrid(p, p, p, indexing='ij'), -1)            # ā = 1; синк: импульс = p точно
    h0 = sum(P[..., i, None, None] * alph[i] for i in range(3)) + m * beta
    q2 = (P ** 2).sum(-1); Vq = np.where(q2 > 0, 8 * math.pi * sig / np.maximum(q2, 1e-30) ** 2, 0.0)
    Vx = np.fft.ifftn(Vq).real * 1.0                                                                  # V(x) = (1/(N a³))Σ_q Ṽ e^{iqx}, a = 1
    return P, h0, Vx

def sigma_of(Pi, Vx, CF=4 / 3, reg=False):
    """Σ(p) = (C_F/2)∫Ṽ(p − q)[Π(q) − Π(p)]: инфракрасно-расходящаяся часть c·Π(p) (бесконечная масса одиночного кварка) вычтена — она коммутирует
    с ρ(p, t) (c(1 − 2ρ) и ρ) и на знак моря и динамику бесцветных мезонов не влияет; без вычета TDHF теряет точность на огромных частотах."""
    Pix = np.fft.ifftn(Pi, axes=(0, 1, 2)); S = np.fft.fftn(Vx[..., None, None] * Pix, axes=(0, 1, 2))
    return (CF / 2) * (S - Vx[0, 0, 0] * Pi if reg else S)        # в щели — полная Σ (она решает, что занято); в динамике — без c·Π (коммутирует с ρ)

def sign_h(h):
    e, U = np.linalg.eigh(h); return np.einsum('...ij,...j,...kj->...ik', U, np.sign(e), U.conj())

def gap(Ng, sig, m, it=400, mix=0.5, tol=1e-9, Pi0=None):
    P, h0, Vx = setup(Ng, sig, m); Pi = sign_h(h0 + 0.3 * beta) if Pi0 is None else Pi0
    for k in range(it):
        Pn = sign_h(h0 + sigma_of(Pi, Vx)); d = np.abs(Pn - Pi).max(); Pi = mix * Pn + (1 - mix) * Pi
        if d < tol: break
    Pi = sign_h(h0 + sigma_of(Pi, Vx)); cond = -0.5 * np.real(np.einsum('ij,...ji->...', beta, Pi)).mean()          # ⟨ψ̄ψ⟩ на цвет на ячейку (a = 1)
    Ms = 0.25 * np.real(np.einsum('ij,...ji->...', beta, Pi))                                                     # sin φ(p) — киральный угол
    return Pi, cond, Ms, P, h0, Vx, d

def tdhf(Pi, h0, Vx, kick, T=60.0, dt=0.05, eps=1e-4):
    """мезоны в покое: ρ = (1 − Π)/2, пинок e^{iεΓ}, ρ̇ = −i[h[ρ], ρ] (средняя точка); отклик tr(Γρ)."""
    G = 1j * beta @ g5 if kick == 'ps' else beta                                                                  # ψ̄iγ5ψ: ψ†βiγ5ψ; ψ̄ψ: ψ†βψ
    Gh = 0.5 * (G + G.conj().T); e, U = np.linalg.eigh(Gh); Uk = U @ np.diag(np.exp(1j * eps * e)) @ U.conj().T
    rho = 0.5 * (np.eye(4) - Pi); rho = Uk @ rho @ Uk.conj().T
    def H(r): return h0 + sigma_of(np.eye(4) - 2 * r, Vx, reg=True)
    def step(r, h, tau):
        e_, V_ = np.linalg.eigh(h); Ut = np.einsum('...ij,...j,...kj->...ik', V_, np.exp(-1j * tau * e_), V_.conj()); return Ut @ r @ np.conj(np.swapaxes(Ut, -1, -2))
    ts, sg = [], []
    for s in range(int(T / dt)):
        ts.append(s * dt); sg.append(np.real(np.einsum('ij,...ji->...', Gh, rho)).sum()); rm = step(rho, H(rho), dt / 2); rho = step(rho, H(rm), dt)
    ts = np.array(ts); sg = np.array(sg); sg -= np.polyval(np.polyfit(ts, sg, 1), ts)
    om = np.linspace(0.02, 6, 6000); S = np.abs(np.exp(-1j * np.outer(om, ts)) @ (sg * np.hanning(len(ts)))); S /= S.max()
    pk = [(om[i], S[i]) for i in range(1, len(om) - 1) if S[i] > S[i - 1] and S[i] > S[i + 1] and S[i] > 0.08]
    return sorted(pk)[:4]

def pion(Pi0, Ng, sig, mq, T, dt=0.1):
    """масса пиона: аксиальный пинок e^{iεγ5} (поворот конденсата), отклик ψ̄iγ5ψ(t), низшая частота; при m → 0 — Голдстоун, при малых m — m_π ∝ √m (ГОР)."""
    Pm, cm, Ms, P, h0, Vx, d = gap(Ng, sig, mq, Pi0=Pi0)
    e, U = np.linalg.eigh(g5); Uk = U @ np.diag(np.exp(1j * 1e-4 * e)) @ U.conj().T; rho = Uk @ (0.5 * (np.eye(4) - Pm)) @ Uk.conj().T
    H = lambda r: h0 + sigma_of(np.eye(4) - 2 * r, Vx, reg=True)
    def step(r, h, tau):
        e_, V_ = np.linalg.eigh(h); Ut = np.einsum('...ij,...j,...kj->...ik', V_, np.exp(-1j * tau * e_), V_.conj()); return Ut @ r @ np.conj(np.swapaxes(Ut, -1, -2))
    ts, sg = [], []
    for s_ in range(int(T / dt)):
        ts.append(s_ * dt); sg.append(np.real(np.einsum('ij,...ji->...', 1j * beta @ g5, rho)).sum()); rm = step(rho, H(rho), dt / 2); rho = step(rho, H(rm), dt)
    ts = np.array(ts); sg = np.array(sg) - np.mean(sg); om = np.linspace(0.002, 1.2, 4000); S = np.abs(np.exp(-1j * np.outer(om, ts)) @ (sg * np.hanning(len(ts))))
    return om[int(np.argmax(S))]

if __name__ == '__main__' and os.environ.get('PION', '0') == '1':
    T0 = time.time(); asq = float(os.environ.get('ASQ', '0.5')); sig = asq ** 2; Ng = int(round(float(os.environ.get('LSQ', '8')) / asq)); sq = math.sqrt(sig)
    Pi0, c0, Ms, *_ = gap(Ng, sig, 0.0)
    print('m = 0, a√σ = %.2f, решётка %d³: конденсат на цвет %+.4f σ^{3/2}; sinφ(0) = %.3f   %.0f с' % (asq, Ng, c0 / sig ** 1.5, Ms[0, 0, 0], time.time() - T0), flush=True)
    for mm, T in [(0.003, 1200), (0.01, 600), (0.03, 400), (0.1, 400)]:
        w = pion(Pi0, Ng, sig, mm * sq, T) / sq; print('пион: m/√σ = %.3f — m_π/√σ = %.4f, m_π²/m = %.2f   %.0f с' % (mm, w, w * w / mm, time.time() - T0), flush=True)

if __name__ == '__main__' and os.environ.get('PION', '0') != '1':
    T0 = time.time(); Lsq = float(os.environ.get('LSQ', '8'))
    for asq in [float(v) for v in os.environ.get('ASQ', '0.5,0.35,0.25').split(',')]:             # a√σ: шаг решётки счёта в единицах √σ; коробка L√σ фиксирована
        sig = asq ** 2; Ng = int(round(Lsq / asq))
        Pi, cond, Ms, P, h0, Vx, d = gap(Ng, sig, 0.0)
        print('m = 0, a√σ = %.2f (σ = %.4f, решётка %d³, L√σ = %.1f): невязка %.1e; конденсат на цвет ⟨ψ̄ψ⟩/σ^{3/2} = %+.4f; sinφ при |p| ≈ 0: %.3f   %.0f с'
              % (asq, sig, Ng, Ng * asq, d, cond / sig ** 1.5, Ms[0, 0, 0], time.time() - T0), flush=True)
        if os.environ.get('TD', '1') == '1':
            for m in [float(v) for v in os.environ.get('MS', '0,0.05').split(',')]:
                Pm, cm, *_r = gap(Ng, sig, m * math.sqrt(sig), Pi0=Pi); _, _, _, P2, h02, Vx2, _ = gap(Ng, sig, m * math.sqrt(sig), it=1, Pi0=Pm)
                ps = tdhf(Pm, h02, Vx2, 'ps', T=float(os.environ.get('TT', '30')) / asq, dt=0.05)
                print('   m/√σ = %.2f: псевдоскаляр — частоты отклика /√σ: %s   %.0f с' % (m, ' '.join('%.3f(%.2f)' % (w / math.sqrt(sig), a) for w, a in ps), time.time() - T0), flush=True)

"""Д1-связь: наведённая калибровочная жёсткость 4D-фермиона Вильсона массы μ на решётке (журнал `track31-doc` §147).
Постоянное поле: тор L×L с n квантами потока (b = 2πn/L² на плакет, калибровка Ландау с поправкой на шве), две поперечные оси — решёточные импульсы; F(b) = −⟨ln|det D|⟩ на узел;
наведённая жёсткость единичного заряда π_D(μ) = 2[F(b) − F(0)]/b² (в непрерывном ≈ (1/12π²)·ln(Λ²/μ²) + const). Проверки: квадратичность по b (n = 1, 2); наклон по ln μ → −1/(6π²)."""
import os, sys, math, time, numpy as np
T0 = time.time(); L = int(os.environ.get('L', '16')); Np = int(os.environ.get('NP', '8')); r = 1.0
s1 = np.array([[0, 1], [1, 0]], complex); s2 = np.array([[0, -1j], [1j, 0]]); s3 = np.diag([1, -1]).astype(complex); I2 = np.eye(2)
G = [np.kron(s1, s1), np.kron(s1, s2), np.kron(s1, s3), np.kron(s2, I2)]
def build(m, b, pz, pt):
    N = L * L; D = np.zeros((4 * N, 4 * N), complex)
    diag = (2 * r + m + r * (1 - math.cos(pz)) + r * (1 - math.cos(pt))) * np.eye(4) + 1j * math.sin(pz) * G[2] + 1j * math.sin(pt) * G[3]
    idx = lambda x, y: (x % L) * L + (y % L)
    for x in range(L):
        for y in range(L):
            i = idx(x, y); D[4*i:4*i+4, 4*i:4*i+4] += diag
            for mu, (dx, dy) in ((0, (1, 0)), (1, (0, 1))):
                if mu == 0: ph = np.exp(-1j * b * L * y) if x == L - 1 else 1.0          # калибровка Ландау: U_y = e^{ibx}, шов по x
                else: ph = np.exp(1j * b * x)
                j = idx(x + dx, y + dy); Tf = 0.5 * (G[mu] - r * np.eye(4)); Tb = 0.5 * (-G[mu] - r * np.eye(4))
                D[4*i:4*i+4, 4*j:4*j+4] += Tf * ph; D[4*j:4*j+4, 4*i:4*i+4] += Tb * np.conj(ph)
    return D
def F(m, b):
    p = 2 * np.pi * (np.arange(Np) + 0.5) / Np; tot = 0.0
    for a in range(Np):
        for c in range(a, Np):
            mult = 1 if a == c else 2; tot += mult * np.linalg.slogdet(build(m, b, p[a], p[c]))[1]
    return -tot / (Np ** 2 * L * L)
b1 = 2 * np.pi / L ** 2; out = []
for m in [float(x) for x in os.environ.get('MS', '0.1,0.25,0.5,1,1.5,2,3,4,6,10').split(',')]:
    f0 = F(m, 0.0); f1 = F(m, b1); f2 = F(m, 2 * b1)
    p1 = 2 * (f1 - f0) / b1 ** 2; p2 = 2 * (f2 - f0) / (2 * b1) ** 2; out.append((m, p1, p2))
    print('μ = %5.2f: π_D (n = 1) = %.5f, (n = 2) = %.5f   %.0f с' % (m, p1, p2, time.time() - T0), flush=True)
ms = np.array([o[0] for o in out]); ps = np.array([o[1] for o in out])
sl = np.polyfit(np.log(ms[:3]), ps[:3], 1)[0]
np.save(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'work', 'vp4_pd.npy'), np.vstack([ms, ps]))
print('Д1-связь-итог. наклон dπ_D/d ln μ при малых μ = %.4f (непрерывный −1/(6π²) = %.4f); π_D(1) = %.4f' % (sl, -1 / (6 * math.pi ** 2), np.interp(1, ms, ps)))

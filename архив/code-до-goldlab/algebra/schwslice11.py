"""Трек 1+1, хвост: аннигиляция на кристалле — масса Швингера из канала аннигиляции на срезе (журнал `dirac-doc` §69; машина `gap_chain`: срез, счёт, море — знак h).
Модель Швингера (КЭД₂, один аромат): кварк на счётной цепочке среза (точный импульс — синк, киральность точная, двойников нет), поле — мгновенный закон
V(x − y) = −σ|x − y| без нулевой моды (нейтральность), σ = e²/2. Море — самосогласованное (обмен-Фок, как в `gap11`). Колебания моря (ВЗХФ / RPA) с ДВУМЯ членами:
обмен (t-канал, «лестница») и прямой член Хартри — пара сходится в событие, свет, пара (s-канал, аннигиляция). У т’Хоофта (большое N) прямой член подавлен 1/N —
пион безмассовый; у Швингера (N = 1) он есть — и даёт массу μ = e/√π при m = 0 (это аномалия: заряд моря на две киральности).
Эталон — то же парное уравнение на световом фронте (Бергкнофф, `schwinger_lf`): μ(m)/g = 1.000 / 1.133 / 1.440 / 1.914 при m/g = 0 / 0.1 / 0.25 / 0.5; без аннигиляции — т’Хоофт."""
import os, sys, math, time, numpy as np
_HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [_HERE, os.path.abspath(os.path.join(_HERE, '..', '..'))]
os.environ.setdefault('H0V', 'slac')
import gap_chain as G

def rpa_hf(H, V, n, with_h=True):
    """RPA (линейный отклик ВЗХФ) на море H (2n×2n, базис [компонента 1 по узлам, компонента 2 по узлам]) с взаимодействием V (n×n по узлам):
    δΣ[δρ] = Хартри: diag_x Σ_z V(x, z) Σ_c δρ(zc, zc) (на обе компоненты) − Фок: V(x, y)·δρ(xa, yb). Матрицы A, B в базисе частица–дырка, частоты — собственные."""
    e, U = np.linalg.eigh(H); P = np.nonzero(e > 0)[0]; Hh = np.nonzero(e < 0)[0]; Up, Uh = U[:, P], U[:, Hh]; npp, nh = len(P), len(Hh)
    VV = np.block([[V, V], [V, V]])                                                       # V(x, y) для всех пар компонент
    # Фок: ⟨a|−V∘(|c⟩⟨d|)|b⟩ = −Σ_{xy} a*(x) V(x, y) c(x) d*(y) b(y) (по компонентам — поэлементно)
    def fock(A_, B_, C_, D_):                                                             # → тензор [a, b, c, d]
        return -np.einsum('xa,xc,xy,yd,yb->abcd', A_.conj(), C_, VV, D_.conj(), B_, optimize=True)
    def hart(A_, B_, C_, D_):                                                          # ⟨a|diag(V·n[|c⟩⟨d|])|b⟩, n(z) = Σ_comp c(z)d*(z)
        ab = A_.conj()[:n, :, None] * B_[:n, None, :] + A_.conj()[n:, :, None] * B_[n:, None, :]        # [x, a, b]
        cd = C_[:n, :, None] * D_.conj()[:n, None, :] + C_[n:, :, None] * D_.conj()[n:, None, :]        # [z, c, d]
        return np.einsum('xab,xz,zcd->abcd', ab, V, cd, optimize=True)
    K = lambda A_, B_, C_, D_: fock(A_, B_, C_, D_) + (hart(A_, B_, C_, D_) if with_h else 0)
    Nph = npp * nh
    A = np.diag((e[P][:, None] - e[Hh][None, :]).ravel()) + K(Up, Uh, Up, Uh).transpose(0, 1, 2, 3).reshape(Nph, Nph)    # ⟨p|δΣ[|p′⟩⟨h′|]|h⟩
    B = K(Up, Uh, Uh, Up).transpose(0, 1, 3, 2).reshape(Nph, Nph)                                                         # ⟨p|δΣ[|h′⟩⟨p′|]|h⟩
    M = np.block([[A, B], [-B.conj(), -A.conj()]]); w = np.linalg.eigvals(M)
    return np.sort(w.real[(w.real > 1e-6) & (np.abs(w.imag) < 1e-5)])

def ring(n, a, m):
    """кольцо из n событий (счётная координата, шаг ā): точный импульс на кольце k = 2π(j + ½)/L (антипериодично — без нулевой моды фермиона), масса mσ_x;
    закон поля на кольце — функция Грина −∂² без нулевой моды: R(x) = |x| − x²/L − L/6 (вместо |x| − центрирование), V = −σR."""
    L = n * a; j = np.arange(n); k = 2 * math.pi * (np.fft.fftfreq(n, 1.0 / n) + 0.5) / L; d = (j[:, None] - j[None, :]) % n
    Dk = np.array([np.mean(k * np.exp(1j * k * a * q)) for q in range(n)])[d]                  # ∂ → ik: (−i∂) = Σ k e^{ik(x−y)}/n
    H0 = np.block([[Dk, m * np.eye(n)], [m * np.eye(n), -Dk]]); x = np.minimum(d, n - d) * a; R = x - x * x / L - L / 6
    return H0, R, np.block([[R, R], [R, R]])

REF = {0.0: 1.0, 0.1: 1.133, 0.25: 1.440, 0.5: 1.914, 1.0: 2.855}
if __name__ == '__main__' and os.environ.get('RING', '0') == '1':
    T0 = time.time(); a = float(os.environ.get('A', '0.25')); g = math.sqrt(2); sig = math.pi
    for n in [int(v) for v in os.environ.get('NS', '32,48').split(',')]:
        for mg in [float(v) for v in os.environ.get('MS', '0').split(',')]:
            H0, R, D2 = ring(n, a, g * mg); V = -sig * R
            Pi, H, e, res, k = G.gap_h(H0, D2, sig, G.sign_h(ring(n, a, g * mg + 0.6)[0])[0])
            wt = rpa_hf(H, V, n, with_h=False) / g; wa = rpa_hf(H, V, n, with_h=True) / g; kk = wt[wt > 1e-3][:8]
            c = -0.5 * np.real(np.trace(Pi[:n, n:]) + np.trace(Pi[n:, :n])) / (n * a)
            dbl = [wa[i] for i in range(1, len(wa) - 1) if abs(wa[i + 1] - wa[i]) < 1e-6 and (i == 0 or abs(wa[i] - wa[i - 1]) > 1e-6)]   # дублеты ±k (кольцо)
            ks = 2 * math.pi * np.arange(1, 5) / (n * a) / g; wp = dbl[:4]                                         # n-й дублет ↔ k_n = 2πn/L (ветвь бозона)
            mu = [math.sqrt(max(w_ * w_ - kv * kv, 0)) for w_, kv in zip(wp, ks)]
            print('кольцо %d событий (L = %.1f, ā = %.3f), m/g = %.2f: конденсат %+.4f; обмен (т’Хоофт): %s; с аннигиляцией: %s; масса μ = √(ω² − k²) по k = 2πn/L: %s — Бергкнофф %.3f   %.0f с'
                  % (n, n * a, a, mg, c, ' '.join('%.3f' % v for v in kk[:6]), ' '.join('%.3f' % v for v in wa[:9]), ' '.join('%.3f' % v for v in mu), REF.get(mg, float('nan')), time.time() - T0), flush=True)
    sys.exit(0)

if __name__ == '__main__':
    T0 = time.time(); a = float(os.environ.get('A', '0.25')); n = int(os.environ.get('N', '40')); g = math.sqrt(2); sig = math.pi
    xs = np.arange(n) * a; D = G.vlin_dof(np.r_[xs, xs], xs)[:n, :n]; V = -sig * D                                            # V = −σ|x − y| без нулевой моды
    REF = {0.0: 1.0, 0.1: 1.133, 0.25: 1.440, 0.5: 1.914, 1.0: 2.855}
    print('срез — счётная цепочка %d событий, ā = %.3f (длина %.1f = %.1f/g); единицы g = e/√π = √2' % (n, a, n * a, n * a * g), flush=True)
    for mg in [float(v) for v in os.environ.get('MS', '0,0.1,0.25,0.5').split(',')]:
        m = g * mg; H0 = G.h0_count(xs, m); Dd = G.vlin_dof(np.r_[xs, xs], xs)
        Pi, H, e, res, k = G.gap_h(H0, Dd, sig, G.sign_h(G.h0_count(xs, m + 0.6))[0])
        wt = rpa_hf(H, V, n, with_h=False) / g; wa = rpa_hf(H, V, n, with_h=True) / g
        print('m/g = %.2f: море — невязка %.0e; без аннигиляции (обмен): низшие ω/g = %s; с аннигиляцией (обмен + Хартри): %s — Бергкнофф %.3f   %.0f с'
              % (mg, res, ' '.join('%.3f' % v for v in wt[:3]), ' '.join('%.3f' % v for v in wa[:3]), REF.get(mg, float('nan')), time.time() - T0), flush=True)

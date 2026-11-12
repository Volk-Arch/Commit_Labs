"""П2: опыты движка как сцены — Е1 (водород поляризуется в поле) и Е3 (молекула H₂ колеблется, среднее поле + отдача) (журнал `track31-doc` §106).
Е1: сцена «водород + поле F» с внезапным включением; среднее по времени ⟨x⟩ = αF (линейный отклик) ⇒ α против 4.53 a₀³ (Е1, тем же прибором — 4.514).
Е3: сцена «H₂, связь растянута на 1 узел, масса нуклона 20, ядра движутся»; период колебаний расстояния против 2π/ω, ω² = k/μ, k — кривизна энергии статической H₂
того же среднего поля (три релаксации при R = 5, 6, 7 узлов; поле ядер — Фурье-сдвиг, как в сцене с отдачей). Сцены записываются для страницы (готовые сцены, объём 3D)."""
import os, sys, json, math, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab import sandbox as S, engine31 as E

def h2_energy(N, R, kap=0.25, m=1.0, steps=500, dt=0.4):
    sc = S.Scene(N, m, kap); W = sc.W; P = [np.array([-R / 2, 0, 0]), np.array([R / 2, 0, 0])]
    V = sum(E.coulomb_at(W, p, Z=1.0) for p in P); X = W.X.astype(float)
    psi = sum(np.exp(-np.sqrt(((X - p) ** 2).sum(-1)) * m * kap) for p in P); psi /= np.linalg.norm(psi); eT = np.exp(-dt * W.T)
    for k in range(steps):
        Vt = V + sc.Vee(psi ** 2); psi = np.exp(-0.5 * dt * Vt) * psi; psi = np.fft.ifftn(eT * np.fft.fftn(psi)).real; psi = np.exp(-0.5 * dt * Vt) * psi; psi /= np.linalg.norm(psi)
    rho = psi ** 2; hpsi = W.H(V)(psi.ravel()).reshape(W.sh).real
    return 2 * float((psi * hpsi).sum()) + float((rho * sc.Vee(rho)).sum()) + kap / R

if __name__ == '__main__':
    T0 = time.time(); kap = 0.25; out_sc = []
    # ---- Е1 ----
    spec = S.SCENES['водород поляризуется в поле (Е1)']; F = spec['objects'][1]['F']
    rec, sc, hist = S.record(dict(spec, _volume=True), 'водород поляризуется в поле (Е1)'); out_sc.append(rec)
    xs = np.array([h['среднее положение электрона'][0] for h in hist]); ts = np.array([h['t'] for h in hist]); half = ts > ts[-1] * 0.1
    a0 = 1 / kap; Fau = F / kap ** 3; xau = xs[half].mean() / a0; alpha = -xau / Fau          # поле толкает электрон к −x (V = +F·x)
    print('П2-Е1. водород + поле F = %.4f ат. ед. (внезапно), 48³, T = %.0f: среднее ⟨x⟩ = %.5f a₀ ⇒ α = ⟨x⟩/F = %.2f a₀³ (Е1 тем же прибором — 4.514, непрерывный — 4.5)   %.0f с'
          % (Fau, ts[-1], xau, alpha, time.time() - T0), flush=True)
    # ---- Е3 ----
    Es = [h2_energy(48, R) for R in (5.0, 6.0, 7.0)]; k = (Es[2] - 2 * Es[1] + Es[0]) / 1.0; Rmin = 6.0 - (Es[2] - Es[0]) / (2 * k)
    spec = S.SCENES['молекула H₂ колеблется (Е3, отдача)']; mu = spec['Mp'] / 2; om = math.sqrt(k / mu); Tref = 2 * math.pi / om
    print('П2-Е3а. статическая H₂ того же среднего поля (48³): E(R = 5, 6, 7 узлов) = %.5f, %.5f, %.5f ⇒ кривизна k = %.2e, минимум R ≈ %.2f узла (%.2f a₀); μ = %.0f ⇒ период 2π/ω = %.0f   %.0f с'
          % (*Es, k, Rmin, Rmin * kap, mu, Tref, time.time() - T0), flush=True)
    rec, sc, hist = S.record(dict(spec, _volume=True), 'молекула H₂ колеблется (Е3, отдача)'); out_sc.append(rec)
    R = np.array([h['расстояние между ядрами'] for h in hist]); ts = np.array([h['t'] for h in hist]); Et = np.array([h['полная энергия (с отдачей)'] for h in hist])
    Rc = R - 0.5 * (R.max() + R.min()); sg = np.sign(Rc); idx = np.nonzero(sg[:-1] * sg[1:] < 0)[0]
    zc = ts[idx] + (ts[idx + 1] - ts[idx]) * Rc[idx] / (Rc[idx] - Rc[idx + 1])        # все пересечения середины (туда и обратно) — полупериоды
    per = 2 * float(np.mean(np.diff(zc))) if len(zc) >= 2 else float('nan')
    print('П2-Е3. H₂ (растянута на 1 узел, масса нуклона 20, ядра движутся, среднее поле): расстояние %.2f…%.2f узла, период %.0f против 2π/ω = %.0f (отношение %.3f); дрейф полной энергии %.3f %% от энергии связи H₂ (%.4f)   %.0f с'
          % (R.min(), R.max(), per, Tref, per / Tref, 100 * abs(Et[-1] - Et[0]) / abs(Es[1] - 2 * (-kap ** 2 / 2)), abs(Es[1] - 2 * (-kap ** 2 / 2)), time.time() - T0), flush=True)
    fn = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'work', 'scenes.json')
    try: old = json.load(open(fn, encoding='utf-8'))
    except Exception: old = []
    names = {r['name'] for r in out_sc}; old = [o for o in old if o.get('name') not in names] + out_sc
    json.dump(old, open(fn, 'w', encoding='utf-8'), ensure_ascii=False); print('П2. сцены записаны для страницы: %d (всего %d)' % (len(out_sc), len(old)), flush=True)

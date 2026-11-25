"""П2: готовые сцены песочницы с кадрами для просмотрщика (журнал `track31-doc` §83). Каждая сцена из `sandbox.SCENES` прогоняется по правилам мира, пишутся кадры
(срез плотности электрона в плоскости y = 0) и приборы; итог — work/scenes.json (вшивается в страницу песочницы). Проверки — тем же прибором / по формуле."""
import os, sys, math, json, time, base64, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab import sandbox as S
from scipy.optimize import curve_fit

if __name__ == '__main__':
    T0 = time.time(); out = []; only = os.environ.get('ONLY')
    for name, spec0 in S.SCENES.items():
        if only and only not in name: continue
        spec = dict(spec0); fr = []; spec['_frames'] = fr; sc, hist = S.run_scenario(spec)
        ts = [f[0] for f in fr]; F = np.array([f[1] for f in fr]); mx = float(F.max()); U8 = np.round(255 * np.sqrt(F / mx)).astype(np.uint8)
        ser = {}; tm = [h['t'] for h in hist]
        for key in spec['measure']:
            if key == 'населённости уровней атома':
                En2 = -0.125 * sc.kap ** 2; ser['P(1s)'] = [h[key][0][1] for h in hist]; ser['P(n = 2)'] = [sum(p for e, p in h[key] if abs(e - En2) < 0.15 * abs(En2)) for h in hist]
            elif key == 'среднее положение электрона': ser['⟨x⟩ / a₀'] = [h[key][0] * sc.m * sc.kap for h in hist]
            else: ser[key] = [h[key] for h in hist]
        check = ''
        if 'пролёт' in name: check = 'P(1s) = %.4f, P(n = 2) = %.5f (Е2: 0.9073 и 0.03181)' % (ser['P(1s)'][-1], ser['P(n = 2)'][-1])
        if 'перезарядка' in name:
            t = np.array(tm); y = np.array(ser['заселённость у второго ядра']); f = lambda t, A, om, c: c + A * np.sin(om * t / 2) ** 2
            p, _ = curve_fit(f, t, y, p0=[y.max() - y.min(), 0.0189, y.min()]); check = 'период %.0f против 2π/ΔE = 333 (расщепление H₂⁺ той же решётки, §82): %.3f' % (2 * math.pi / p[1], 2 * math.pi / p[1] / 333.06)
        if 'поле' in name:
            t = np.array(tm); y = np.array(ser['норма']); sel = t > 250; k = -np.polyfit(t[sel], np.log(y[sel]), 1)[0]; Fau = 0.08; wL = 4 / Fau * math.exp(-2 / (3 * Fau))
            check = 'скорость ионизации %.4f ат. ед.⁻¹ (наклон ln нормы при t > 250, после выхода волны к поглощающему краю) против асимптотической формулы Ландау (4/F)e^{−2/(3F)} = %.4f при F = 0.08 ат. ед. (при таком поле она завышает): %.2f' % (k * 16, wL, k * 16 / wL)
        print('сцена «%s»: %d кадров, %d замеров; %s   %.0f с' % (name, len(fr), len(hist), check, time.time() - T0), flush=True)
        out.append(dict(name=name, ref=spec0.get('ref', ''), check=check, N=sc.N, a0=1 / (sc.m * sc.kap), t=ts, frames=base64.b64encode(U8.tobytes()).decode(), shape=list(U8.shape),
                        nuclei=[f[2] for f in fr], tm=tm, series=ser, objects=[{k: (list(v) if isinstance(v, tuple) else v) for k, v in o.items()} for o in spec0['objects']]))
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'work', 'scenes.json')
    if only and os.path.exists(p):
        old = [s for s in json.load(open(p)) if only not in s['name']]; out = old + out
    json.dump(out, open(p, 'w'), ensure_ascii=False); print('записано: work/scenes.json (%d сцен, %.1f МБ)' % (len(out), os.path.getsize(p) / 1e6), flush=True)

"""П2: «Боб» как сцена — два готовых атома водорода пролетают друг мимо друга, обмен запутывает спины (журнал `track31-doc` §111).
Облака — живые (среднее поле, атом B движется: электрон несёт импульс m·v — сдвиг Галилея); спины — H = J(R(t)) S₁·S₂, J(R) — Гайтлер — Лондон на той же решётке (как `bob31`).
Проверки: (1) фаза из сцены против интеграла ∫J(R(t))dt по той же прямой (проверка интегрирования); (2) облако B идёт за своим ядром (до встречи); (3) итог: C = |sin φ|, CHSH = 2√(1 + C²)."""
import os, sys, json, math, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab import sandbox as S

if __name__ == '__main__':
    T0 = time.time(); name = 'Боб: два атома запутывают спины при пролёте'; spec = S.SCENES[name]
    rec, sc, hist = S.record(dict(spec, _volume=True), name)
    o = spec['objects'][1]; p0 = np.array(o['pos'], float); v = np.array(o['vel'], float); T = spec['run']['T']
    ts = np.linspace(0, T, 20001); Rt = np.linalg.norm(p0[None, :] + ts[:, None] * v[None, :], axis=1); phi_ref = np.trapezoid([sc.J_of(r) for r in Rt], ts)
    h0 = hist[0]; h1 = hist[len(hist) // 3]; hz = hist[-1]; kap = sc.kap; a0 = 1 / kap; b = float(np.linalg.norm(p0[:2])) / a0; vau = float(np.linalg.norm(v)) / kap
    print('П2-Боб. два водорода, прицельный параметр %.1f a₀, скорость %.3f ат. ед., 48³, среднее поле: фаза обмена из сцены φ = %.4f против ∫J dt по прямой %.4f; облако B у своего ядра: %.3f (начало) → %.3f (до встречи); '
          'итог C = |sin φ| = %.3f, CHSH = %.3f (граница Белла 2, Цирельсон 2.828)   %.0f с'
          % (b, vau, hz['фаза обмена спинов φ'], phi_ref, h0['второй электрон у второго ядра (2.5 a₀)'], h1['второй электрон у второго ядра (2.5 a₀)'], hz['согласованность спинов'], hz['CHSH (наибольшее)'], time.time() - T0), flush=True)
    fn = os.environ.get('SCENES_FILE') or os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'work', 'scenes.json')
    try: old = json.load(open(fn, encoding='utf-8'))
    except Exception: old = []
    old = [x for x in old if x.get('name') != name] + [rec]; json.dump(old, open(fn, 'w', encoding='utf-8'), ensure_ascii=False); print('П2. сцена записана для страницы (всего %d)' % len(old), flush=True)

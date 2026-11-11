"""§337: сцены конструктора с новыми предметами (литий, позитрон) — записываются для страницы песочницы (work/scenes.json).
(а) литий в поле: оболочки по очереди — внешний 2s уходит, внутренний 1s остаётся; (б) протон пролетает мимо лития: перезарядка внешнего электрона;
(в) позитрон на водород: ядро отталкивает позитрон, облако электрона тянется к нему; полная энергия (с отдачей) сохраняется."""
import os, sys, json, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab import sandbox as S
if __name__ == '__main__':
    T0 = time.time(); out = []; which = os.environ.get('SC', 'абв')
    if 'а' in which:
        nm = 'литий в поле: первым уходит внешний электрон'; rec, sc, hist = S.record(dict(S.SCENES[nm], _volume=True, _vstride=4), nm); out.append(rec)
        o = [h['внешний электрон лития (2s): норма'] for h in hist]; i = [h['внутренний электрон лития (1s): норма'] for h in hist]
        print('(а) литий в поле F = 0.015 ат. ед. (80³, T = 30 ат. ед.): внешний 2s %.3f → %.3f, внутренний 1s %.4f → %.4f   %.0f с' % (o[0], o[-1], i[0], i[-1], time.time() - T0), flush=True)
    if 'б' in which:
        nm = 'протон пролетает мимо лития и забирает внешний электрон'; rec, sc, hist = S.record(dict(S.SCENES[nm], _volume=True, _vstride=4), nm); out.append(rec)
        b = [h['внешний электрон лития у второго ядра (2.5 a₀)'] for h in hist]; o = [h['внешний электрон лития (2s): норма'] for h in hist]; i = [h['внутренний электрон лития (1s): норма'] for h in hist]
        print('(б) протон мимо лития (v = 0.5 ат. ед., прицел 3 a₀): внешний электрон у протона после пролёта %.3f (наибольшее %.3f), норма 2s %.3f, 1s %.4f   %.0f с' % (b[-1], max(b), o[-1], i[-1], time.time() - T0), flush=True)
    if 'в' in which:
        nm = 'позитрон налетает на водород'; rec, sc, hist = S.record(dict(S.SCENES[nm], _volume=True, _vstride=4), nm); out.append(rec)
        E = np.array([h['полная энергия (с отдачей)'] for h in hist]); z = [h['позитрон: положение вдоль z, a₀'] for h in hist]; e = [h['электрон атома: сдвиг вдоль z, a₀'] for h in hist]
        k = int(np.argmax(np.abs(e)))
        print('(в) позитрон на водород (кинетика %.2f ат. ед.): ближе всего к ядру z = %.2f a₀; облако электрона сдвигается до %+.3f a₀ к позитрону (при z позитрона %.2f); полная энергия: дрейф %.1e ат. ед.   %.0f с'
              % (0.5 * (0.25 / 0.25) ** 2, min(np.abs(z)), e[k], z[k], (E.max() - E.min()) / 0.0625, time.time() - T0), flush=True)
    fn = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'work', 'scenes.json')
    try: old = json.load(open(fn, encoding='utf-8'))
    except Exception: old = []
    names = {r['name'] for r in out}; old = [o for o in old if o.get('name') not in names] + out
    json.dump(old, open(fn, 'w', encoding='utf-8'), ensure_ascii=False); print('сцены записаны: %d (всего %d)' % (len(out), len(old)), flush=True)
    print('сцены конструктора: готово')

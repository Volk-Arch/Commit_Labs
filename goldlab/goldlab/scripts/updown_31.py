"""§434: почему низ платит на «до», а верх на «после». Алгебра 16 (пять битов тени: плоскости 0, 1 — слабые/толстые, 2, 3, 4 — цвет), дираковские пары ψᵀ C Γᵃ ψ
(форма 10, ось a в толстых плоскостях — бидублет хиггса). «Пусто» — как у ν^c = |00000⟩: единственная пара на первом шаге под зерном (§423) — ν^cν^c.
Сторона пары: «после» — правый партнёр (слабые биты 00 или 11, мультиплет с ν^c), «до» — левая частица (слабые 01 или 10).
Проверяется для всех пар: плоскость-зритель (задетая формой, бит одинаков) пуста ⟺ правый партнёр «верхний» (слабые 00, как у ν^c) ⟺ перевёрнутый слабый бит пуст на «после»;
зритель занят ⟺ «нижний» ⟺ перевёрнутый слабый бит пуст на «до». На языке «левая → настоящая правая» (правая — дополнение партнёра) поворот меняет один бит — зритель:
у верха 0 → 1 (заполняет), у низа 1 → 0 (опустошает); цвет не меняется. Если «пусто» отсчитывать от |11111⟩ (пара другого мультиплета), верх и низ меняются местами."""
import os, sys, itertools
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..'))
from goldlab.instruments.spinor10 import G, C, bits
S16 = [i for i in range(32) if sum(bits[i]) % 2 == 0]                     # мультиплет, где лежит |00000⟩ = ν^c
def name(b):
    w, c = b[:2], b[2:]; lep = sum(c) in (0, 3)
    if w in ((0, 0), (1, 1)): return ('ν^c' if lep else 'u^c') if w == (0, 0) else ('e^c' if lep else 'd^c')
    return 'l' if lep else 'q'
def table(S, empty=0):
    rows = {}
    for a in range(4):                                                     # оси толстых плоскостей
        M = C @ G[a]
        for i, k in itertools.combinations(S, 2):
            if abs(M[i, k]) < 1e-9 and abs(M[k, i]) < 1e-9: continue
            bi, bk = bits[i], bits[k]; same = [p for p in range(5) if bi[p] == bk[p]]
            if len(same) != 1: continue
            L, R = (bi, bk) if name(bk).endswith('^c') else (bk, bi)
            v = same[0]; fw = 1 - v; Rt = tuple(1 - x for x in R)            # зритель, перевёрнутый слабый; Rt — настоящая правая частица
            ch = [p for p in range(5) if L[p] != Rt[p]]
            key = (name(R), 'пуст' if R[v] == empty else 'занят', '«после»' if R[fw] == empty else '«до»',
                   'плоскость %s: %d → %d' % (','.join(map(str, ch)), L[ch[0]], Rt[ch[0]]) if len(ch) == 1 else 'плоскостей %d' % len(ch), 'зритель' if ch == [v] else '')
            rows[key] = rows.get(key, 0) + 1
    return rows
if __name__ == '__main__':
    print('16 с ν^c = |00000⟩; пары ψᵀCΓᵃψ, a — толстая ось (бидублет):')
    for (n, v, f, ch, vw), c in sorted(table(S16).items()):
        print('   %-3s: зритель %-5s; перевёрнутый слабый бит пуст на %-7s; левая → правая: %s (%s) — пар %d' % (n, v, f, ch, vw, c))
    T = table(S16, empty=1)
    print('«пусто» от |11111⟩: ' + '; '.join('%s — зритель %s' % (n, v) for (n, v, f, ch, vw) in sorted(T)))
    print('верх и низ: готово')

"""Разбор гипотез другой ИИ про «где живёт пятёрка» (журнал `track31-doc` §64а).
 Г1 ИИ: «5 битов — вершины 4-симплекса; 16 = пространство Фока 5 вершин с чётностью; SO(10) — симметрия перестановок 5 вершин».
   а) пространство Фока 5 фермионных мод = спинор SO(10) — проверка: все билинейные c†c, cc, c†c† замыкаются в алгебру размерности 45 = dim so(10); чётность коммутирует → 16 + 16;
   б) перестановки 5 вершин — конечная группа S₅ (120), а не SO(10); разложение 16 по S₅: выделенного разбиения 3 + 2 нет (вершины симплекса равноправны);
   в) «чётность из спин-структуры» — точнее суперотбор фермионной чётности: состояния с чётным и нечётным числом фермионов нельзя смешивать → физический сектор — 16 (какой — выбор левизны).
 Г2 ИИ: «5 фундаментальных связей у события» — у лоренц-инвариантного кристалла числа связей нет (§53). Г3 ИИ: «4 бита Дирака + 1 бит знака» — спинор Дирака 4 = 2 бита, а не 4.
 Где у нас «5»: группа покоя икосианового кристалла A₅ (§57) = чётные перестановки 5 кубов, вписанных в додекаэдр, — но она вращает пространство (как тетраэдр в `spin-doc`)."""
import itertools, numpy as np

def jw(n):
    """операторы уничтожения c_i в представлении Йордана — Вигнера (2ⁿ)"""
    a = np.array([[0, 1], [0, 0]]); z = np.diag([1, -1]); I = np.eye(2); C = []
    for i in range(n):
        M = np.array([[1.0]])
        for k in range(n): M = np.kron(M, z if k < i else (a if k == i else I))
        C.append(M)
    return C

def lie_dim(gens, tol=1e-9):
    basis = []
    def add(M):
        v = M.ravel();
        if basis:
            B = np.array(basis); coef = np.linalg.lstsq(B.T, v, rcond=None)[0]; r = v - B.T @ coef
        else: r = v
        if np.linalg.norm(r) > tol: basis.append(r / np.linalg.norm(r)); return True
        return False
    for g in gens: add(g)
    changed = True
    while changed:
        changed = False; B = [b.reshape(gens[0].shape) for b in basis]
        for i in range(len(B)):
            for j in range(i + 1, len(B)):
                if add(B[i] @ B[j] - B[j] @ B[i]): changed = True
    return len(basis)

if __name__ == '__main__':
    n = 5; C = jw(n); Cd = [c.T for c in C]; gens = []
    for i in range(n):
        for j in range(n):
            gens.append(1j * (Cd[i] @ C[j] + Cd[j] @ C[i] - (np.eye(2 ** n) if i == j else 0)) if i <= j else (Cd[i] @ C[j] - Cd[j] @ C[i]))
    for i, j in itertools.combinations(range(n), 2):
        gens += [C[i] @ C[j] - Cd[j] @ Cd[i], 1j * (C[i] @ C[j] + Cd[j] @ Cd[i])]
    gens = [g for g in gens if np.abs(g).max() > 0]
    d = lie_dim([np.asarray(g, complex) for g in gens])
    Nop = sum(Cd[i] @ C[i] for i in range(n)); Par = np.diag((-1) ** np.round(np.diag(Nop)).astype(int))
    comm = max(np.abs(g @ Par - Par @ g).max() for g in gens)
    print('Г1 ИИ (а): пространство Фока 5 фермионных мод — %d состояний; билинейные замыкаются в алгебру размерности %d (so(10): 45); чётность числа фермионов коммутирует с ними (|[P, g]| ≤ %.0e) '
          '→ 16 + 16 — верно: Фок 5 мод = спинор SO(10)' % (2 ** n, d, comm), flush=True)
    # б) S₅ на чётном секторе: характер
    occ = [s for s in itertools.product((0, 1), repeat=5) if sum(s) % 2 == 0]
    def cyc_type(p):
        seen = set(); t = []
        for i in range(5):
            if i in seen: continue
            j = i; L = 0
            while j not in seen: seen.add(j); j = p[j]; L += 1
            t.append(L)
        return tuple(sorted(t))
    chi = {}
    for p in itertools.permutations(range(5)):
        fix = sum(1 for s in occ if tuple(s[p[i]] for i in range(5)) == s); chi.setdefault(cyc_type(p), []).append(fix)
    chi = {k: v[0] for k, v in chi.items()}
    print('Г1 ИИ (б): перестановки 5 вершин — S₅ (120 элементов, конечная), а не SO(10) (45 параметров); на 16 действует перестановкой наборов: характер по классам %s — орбиты по числу «да» '
          '(0, 2, 4: 1 + 10 + 5), без выделенного 3 + 2: равноправные вершины симплекса не отличают цвет от слабого' % chi, flush=True)
    print('Г1 ИИ (в): «чётность» — суперотбор фермионной чётности (нельзя смешивать чётное и нечётное число фермионов) — ✓ объясняет, почему физический сектор — половина (16); какая — выбор левизны', flush=True)
    print('Г2 ИИ: «5 фундаментальных связей» — у кристалла нет фиксированного числа связей (лоренц-инвариантность, §53) — ✗; Г3 ИИ: спинор Дирака — 4 компоненты = 2 бита, не 4; '
          'у кристалла 4 бита = 2 спиновых (мир) + 2 тени (§61) — ✗ в такой форме', flush=True)
    print('где у нас «5»: группа покоя икосианового кристалла A₅ (60, §57) — это чётные перестановки 5 вписанных в додекаэдр кубов; но она вращает пространство (как тетраэдр в spin-doc давал '
          'пространство и спин) — биты на ней были бы пространственными, не внутренними', flush=True)

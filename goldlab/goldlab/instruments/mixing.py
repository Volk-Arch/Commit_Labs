"""СМЕШИВАНИЕ ПОКОЛЕНИЙ — кварки (CKM) и нейтрино (PMNS) из той же лестницы копий, что и массы (опыт ckmedge_31, куски ckmphase_31, crossmix_31, tbmvac_31, mutau_31;
журнал track31-doc §376–§381, §441, §606).
  1. Переход между соседними поколениями — из направления итератора (amps): низ по ходу = √ отношения мест копий; верх против хода, краевая ступень 2–1 (k=0) = τ⁻⁵ (сошедшиеся τ⁻¹⁰, §451). Прежнее зеркало П4 заменено (журнал §496/§606).
  2. Левые повороты «от тяжёлого» U = R₂₃·R₁₂, V = U_верх†·U_низ; фаза между поворотами верха и низа у пары — 0 или четверть оборота (ckm, PH).
  3. Перекрёстные места соседних копий (cross_sites, texture) — текстура низа с внедиагональными местами.
  4. Нейтрино: дираковский поворот = верх (UD), заряженные лептоны Ue, вакуум без метки поколения — демократический столбец (columns), углы и Ярлског (angles, jarlskog);
     перекрытия семейств в поколениях (G_gen, из thin_families)."""
import numpy as np
from goldlab.instruments.masses import C, P1, Nt, t2, rk, R2, tau
from goldlab.instruments import thin_families as TF

EXP_CKM = dict(us=0.2250, cb=0.0410, ub=0.00369, td=0.0086, ts=0.0403, J=3.08e-5)
EXP_PMNS = (33.4, 49.0, 8.6)                                                            # θ₁₂, θ₂₃, θ₁₃, градусы
A_32, B_21 = np.sqrt(C[1] / C[0]), np.sqrt(C[2] / C[1])                                 # два числа лестницы копий: 0.1833, 0.1406

def rot(i, j, s, ph=0.0):
    M = np.eye(3, dtype=complex); c = np.sqrt(1 - s * s); M[i, i] = M[j, j] = c; M[i, j] = s * np.exp(-1j * ph); M[j, i] = -s * np.exp(1j * ph); return M
def ckm(d21, d32, u21, u32, p21, p32, heavy_first=True):
    """|V| и |J| по переходам низа и верха и фазам пар (2–1, 3–2)."""
    if heavy_first: Ud, Uu = rot(1, 2, d32) @ rot(0, 1, d21), rot(1, 2, u32, p32) @ rot(0, 1, u21, p21)
    else: Ud, Uu = rot(0, 1, d21) @ rot(1, 2, d32), rot(0, 1, u21, p21) @ rot(1, 2, u32, p32)
    V = Uu.conj().T @ Ud; J = np.imag(V[0, 1] * V[1, 2] * np.conj(V[0, 2]) * np.conj(V[1, 1]))
    A = np.abs(V); return dict(us=A[0, 1], cb=A[1, 2], ub=A[0, 2], td=A[2, 0], ts=A[2, 1], J=abs(J))
def amps():
    """Амплитуды (низ 2–1, низ 3–2, верх 2–1, верх 3–2) из направления итератора — не выбор зеркала (00-СБОРКА §2.1, опыт ckmedge_31).
    Низ по ходу сжатия: 3–2 = √(C₁/C₀) = a; 2–1 добирает сумму квадратов (V_us сохранён).
    Верх против хода (§434/§441): 3–2 (k=1) внутри лестницы = b; краевая 2–1 (k=0, цель вне лестницы) опирается только
    на сошедшиеся (доля τ⁻¹⁰ = τ⁻⁴·τ⁻⁶, §451) ⇒ амплитуда √τ⁻¹⁰ = τ⁻⁵ = 0.0902 = tan θ₁₂(верх) опыта (0.2 %).
    Все шесть чисел CKM в 2–13 % от опыта; прежнее зеркало П4 давало V_ub ×2.15, J ×1.52 (история — журнал §496/§606)."""
    a, b = A_32, B_21
    u21 = tau ** -5; d21 = np.sqrt(a * a + b * b - tau ** -10)
    return d21, a, u21, b
PH = [(0, 0), (np.pi / 2, 0), (0, np.pi / 2), (np.pi / 2, np.pi / 2)]
def fmt(r): return '  '.join('%s %.4g (×%.2f)' % (k, r[k], r[k] / EXP_CKM[k]) for k in ('us', 'cb', 'ub', 'td', 'ts', 'J'))
def near(r, tol=0.1): return abs(r['us'] / EXP_CKM['us'] - 1) < tol and abs(r['cb'] / EXP_CKM['cb'] - 1) < tol

# ---------- перекрёстные места ----------
_r = [rk(k) for k in range(3)]
def cross_sites(a, b): return (Nt * (t2 < _r[a]) * P1(_r[b], R2 - t2)).sum()           # места: метки копии a, плоскость движения в круге копии b
D1 = {(0, 1): cross_sites(1, 0), (1, 2): cross_sites(2, 1)}; D2 = {(0, 1): cross_sites(0, 1), (1, 2): cross_sites(1, 2)}; D3 = {k: np.sqrt(D1[k] * D2[k]) for k in D1}
def texture(up, lo):
    """текстура низа: диагональ C(k), над и под диагональю — перекрёстные места; левые углы (θ32, θ21, θ31) и сингулярные числа."""
    M = np.diag(C).astype(float); M[0, 1], M[1, 2], M[1, 0], M[2, 1] = up[(0, 1)], up[(1, 2)], lo[(0, 1)], lo[(1, 2)]
    U, s, _ = np.linalg.svd(M); U = np.abs(U); return U[0, 1], U[1, 2], U[0, 2], s

# ---------- нейтрино ----------
def columns(pair):
    """демократический, антисимметричный и симметричный по перестановке pair столбцы (индексы 0, 1, 2 = поколения 1, 2, 3)."""
    dem = np.ones(3) / np.sqrt(3); i, j = pair; anti = np.zeros(3); anti[i], anti[j] = 1, -1; anti /= np.sqrt(2)
    sym = np.cross(dem, anti); return {'демокр.': dem, 'антисимм.': anti, 'симм.': sym / np.linalg.norm(sym)}
def angles(P):
    s13 = abs(P[0, 2]); c13 = np.sqrt(1 - s13 ** 2); return np.degrees(np.arcsin(abs(P[0, 1]) / c13)), np.degrees(np.arcsin(abs(P[1, 2]) / c13)), np.degrees(np.arcsin(s13))
def jarlskog(P): return np.imag(P[0, 1] * P[1, 2] * np.conj(P[0, 2]) * np.conj(P[1, 1]))
def Ue(p21, p32): return rot(1, 2, A_32, p32) @ rot(0, 1, B_21, p21)                     # заряженные лептоны — как низ
UD = rot(1, 2, B_21, 0.0) @ rot(0, 1, A_32, np.pi / 2)                                    # дираковский поворот нейтрино = верх (§378, П6)
PMNS_PAIRS = {'зеркало 1 ↔ 3 (кристалл)': (0, 2), 'μ ↔ τ, 2 ↔ 3 (стандарт)': (1, 2), 'e ↔ μ, 1 ↔ 2': (0, 1)}
_P = np.eye(3)[::-1]; G_gen = _P @ TF.G @ _P                                              # перекрытия семейств в номерах поколений 1, 2, 3

"""Карта окна (журнал `track31-doc` §159): 19 типов меток и золотой 6-куб в проекции; читает work/ovanat.json (из ovanat_31), пишет work/golden_cube_map.png."""
import json, itertools, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
J = json.load(open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..', '..', 'work', 'ovanat.json'))); T = J['types']; E = J['edges']
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': '#52514e', 'text.color': '#0b0b0b', 'axes.labelcolor': '#52514e', 'xtick.color': '#52514e', 'ytick.color': '#52514e'})
fig = plt.figure(figsize=(15, 7.2), facecolor='#fcfcfb')
# --- левая панель: типы меток
ax = fig.add_axes([0.04, 0.09, 0.50, 0.80]); ax.set_facecolor('#fcfcfb')
names = {(0,0,0,6): 'вершины', (1,0,0,5): 'середины рёбер', (2,0,0,4): 'центры квадратов', (3,0,0,3): 'центры кубов', (4,0,0,2): 'центры 4-граней',
         (5,0,0,1): 'центры 5-граней', (6,0,0,0): 'центр', (0,0,1,5): 'стенка вершина–ребро', (1,0,1,4): 'на квадратах', (5,1,0,0): '', (4,1,0,1): ''}
pos = {}
for i, t in enumerate(T):
    n0, na, n1, nt = t['t']; x = n0 + (0.35 if na else 0); y = n1 + (0.55 if na else 0); pos[i] = (x, y)
for e in E:
    (x1, y1), (x2, y2) = pos[e['a']], pos[e['b']]
    ax.plot([x1, x2], [y1, y2], color='#b5b3ad', lw=0.4 + 1.2 * np.log10(e['n']) / 3.6, zorder=1)
W = np.array([t['Wmin'] for t in T]); norm = LogNorm(8, 1500); cmap = plt.get_cmap('Blues_r')
for i, t in enumerate(T):
    x, y = pos[i]; s = 160 + 900 * np.sqrt(t['n'] / 1440)
    ax.scatter([x], [y], s=s, c=[cmap(0.05 + 0.85 * norm(t['Wmin']))], edgecolors='#52514e', linewidths=0.6, zorder=2)
    d3 = t['d3']; lab = names.get(tuple(t['t']), '')
    txt = '%s\n%d мет., W=%.0f' % (lab, t['n'], t['Wmin']) if lab else '%d, W=%.0f' % (t['n'], t['Wmin'])
    ax.annotate(txt, (x, y), xytext=(0, -26 if y < 0.5 else (-30 if y < 1.5 else 16)), textcoords='offset points', ha='center', fontsize=7.5, color='#52514e')
    if d3 > 0.3: ax.annotate('×%.1f' % d3, (x, y), xytext=(13, 9), textcoords='offset points', ha='left', va='bottom', fontsize=9, color='#c0392b', weight='bold', zorder=3)
ax.set_xticks(range(7)); ax.set_xticklabels(['0\n(все ±τ)', '1', '2', '3', '4', '5', '6\n(все 0)'])
ax.set_yticks(range(4)); ax.set_xlim(-0.6, 6.7); ax.set_ylim(-0.7, 3.8)
ax.set_xlabel('сколько координат равны 0  (= размерность грани золотого куба, в центре которой метка)'); ax.set_ylabel('сколько координат равны ±1')
for sp_ in ('top', 'right'): ax.spines[sp_].set_visible(False)
ax.set_title('19 типов меток окна: размер — число меток, цвет — локальная масса W (светлее — тяжелее),\nкрасное ×N — плотность тройки поколений против равномерной; линии — связи (прыжки)', fontsize=10, loc='left', color='#0b0b0b')
ax.text(0.6, 3.55, 'метки с ±0.618 (сдвинуты вверх-вправо): тяжелейшие, W = 120…1484 — край окна', fontsize=7.5, color='#52514e')
# --- правая панель: золотой куб в проекции Петри, рёбра по плоскостям
ax2 = fig.add_axes([0.58, 0.06, 0.40, 0.84]); ax2.set_aspect('equal'); ax2.axis('off')
ang = np.pi * np.arange(6) / 6; P = np.stack([np.cos(ang), np.sin(ang)], 1)
V = np.array(list(itertools.product([-1, 1], repeat=6))); Vp = V @ P
cols = ['#2a78d6', '#eb6834', '#1baf7a']
for a in range(64):
    for k in range(6):
        if V[a, k] < 0:
            b = a + (1 << (5 - k)); ax2.plot([Vp[a, 0], Vp[b, 0]], [Vp[a, 1], Vp[b, 1]], color=cols[k // 2], lw=0.55, alpha=0.55, zorder=1)
mid = []
for a in range(64):
    for k in range(6):
        if V[a, k] < 0: b = a + (1 << (5 - k)); mid.append(((Vp[a] + Vp[b]) / 2, k // 2))
for (m_, j) in mid: ax2.scatter([m_[0]], [m_[1]], s=9, c=cols[j], zorder=2)
ax2.scatter(Vp[:, 0], Vp[:, 1], s=26, c='#0b0b0b', zorder=3)
ax2.set_title('Золотой 6-куб, вершины (±τ)⁶, в проекции на плоскость.\nЧёрное — 64 вершины (дом «одного поколения»).\nЦветное — 192 ребра и их середины по трём плоскостям:\nпоколение j живёт на рёбрах своей плоскости', fontsize=9.5, loc='left', color='#0b0b0b')
for j, nm in enumerate(['плоскость 0 (оси 1–2)', 'плоскость 1 (оси 3–4)', 'плоскость 2 (оси 5–6)']):
    ax2.plot([], [], color=cols[j], lw=2.5, label=nm)
ax2.legend(loc='lower center', bbox_to_anchor=(0.5, -0.04), ncol=3, frameon=False, fontsize=8.5)
fig.savefig(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..', '..', 'work', 'golden_cube_map.png'), dpi=150, facecolor='#fcfcfb'); print('ok')

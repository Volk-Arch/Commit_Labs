"""Генерация векторных PDF-графиков (fig10–fig12) для Paper IV (`papers/paper4_yang_mills_crystal.tex`)."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'papers', 'generated'))
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    'font.family': 'serif', 'font.size': 9.5, 'axes.labelsize': 10,
    'axes.titlesize': 10.2, 'legend.fontsize': 8.2, 'xtick.labelsize': 8.5,
    'ytick.labelsize': 8.5, 'axes.grid': True, 'grid.alpha': 0.25, 'grid.linestyle': '--',
})


def make_fig10_fss():
    b_full = np.array([0.20, 0.24, 0.26, 0.28, 0.32])
    p_f1 = np.array([0.0117, 0.0149, 0.0167, 0.0168, 0.0208])
    p_f2 = np.array([0.0126, 0.0155, 0.0779, 0.4331, 0.5538])
    chi_f1 = np.array([0.04, 0.07, 0.08, 0.10, 0.05])
    chi_f2 = np.array([0.08, 0.07, 922.73, 2.68, 2.05])

    b_loc = np.array([0.60, 1.20, 1.80, 2.40, 3.20])
    p_l1 = np.array([0.0352, 0.0764, 0.1259, 0.1955, 0.3124])
    p_l2 = np.array([0.0370, 0.1079, 0.3649, 0.5195, 0.6325])
    chi_l1 = np.array([0.06, 0.03, 0.09, 0.14, 0.17])
    chi_l2 = np.array([0.04, 0.22, 0.44, 0.17, 0.12])

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8))
    ax = axes[0]
    ax.plot(b_full, p_f1, 'o--', color='#64748b', lw=1.6, ms=5, label=r'$\langle P\rangle$, $V_1$ ($7971$ dia.)')
    ax.plot(b_full, p_f2, 's-', color='#dc2626', lw=2.0, ms=5.5, label=r'$\langle P\rangle$, $V_2$ ($139\,338$ dia.)')
    ax.set_xlabel(r'Bare coupling $\beta$ (full causal-diamond graph)')
    ax.set_ylabel(r'Mean plaquette $\langle P\rangle$')
    ax.set_ylim(-0.02, 0.72)
    ax.set_title('(a) Full non-local action (131 dia./link): 1st-order artifact')
    ax2 = ax.twinx()
    ax2.semilogy(b_full, chi_f1, '^:', color='#94a3b8', lw=1.2, ms=4.5, label=r'$\chi_P$ ($V_1$)')
    ax2.semilogy(b_full, chi_f2, 'd-', color='#991b1b', lw=1.7, ms=5.5, label=r'$\chi_P$ ($V_2$, peak $922.7$)')
    ax2.set_ylabel(r'Susceptibility $\chi_P = N_D\,\mathrm{Var}(P)$ (log)', color='#991b1b')
    ax2.set_ylim(0.01, 3000); ax2.grid(False)
    ax.annotate('Mean-field jump ($\\times 8917$)\nhysteresis $|\\Delta P|=0.022$',
                xy=(0.26, 0.09), xytext=(0.203, 0.45),
                arrowprops=dict(arrowstyle='->', color='#991b1b', lw=1.1),
                fontsize=7.8, color='#991b1b',
                bbox=dict(boxstyle='round,pad=0.25', fc='#fef2f2', ec='#fca5a5'))
    l1, lb1 = ax.get_legend_handles_labels(); l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc='upper left', frameon=True, framealpha=0.92, fontsize=7.3)

    ax = axes[1]
    ax.plot(b_loc, p_l1, 'o--', color='#64748b', lw=1.6, ms=5, label=r'$\langle P\rangle$, $V_1$ ($564$ local)')
    ax.plot(b_loc, p_l2, 's-', color='#0f766e', lw=2.0, ms=5.5, label=r'$\langle P\rangle$, $V_2$ ($4902$ local)')
    ax.set_xlabel(r'Bare coupling $\beta$ (local action, $\mathrm{span}<1.65$)')
    ax.set_ylabel(r'Mean plaquette $\langle P\rangle$')
    ax.set_ylim(-0.02, 0.72)
    ax.set_title('(b) Local crystal action (4.6 dia./link): smooth crossover')
    ax2 = ax.twinx()
    ax2.plot(b_loc, chi_l1, '^:', color='#94a3b8', lw=1.2, ms=4.5, label=r'$\chi_P$ ($V_1$, max $0.17$)')
    ax2.plot(b_loc, chi_l2, 'd-', color='#1d4ed8', lw=1.7, ms=5.5, label=r'$\chi_P$ ($V_2$, max $0.44$)')
    ax2.set_ylabel(r'Susceptibility $\chi_P = N_D\,\mathrm{Var}(P)$ (linear)', color='#1d4ed8')
    ax2.set_ylim(0.0, 0.75); ax2.grid(False)
    ax.annotate('Smooth crossover:\n$\\chi_{\\max}=0.44$, hyst. $=0.0010$',
                xy=(1.80, 0.365), xytext=(0.68, 0.50),
                arrowprops=dict(arrowstyle='->', color='#0f766e', lw=1.1),
                fontsize=7.8, color='#0f766e',
                bbox=dict(boxstyle='round,pad=0.25', fc='#f0fdfa', ec='#5eead4'))
    l1, lb1 = ax.get_legend_handles_labels(); l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc='lower right', frameon=True, framealpha=0.92, fontsize=7.3)

    fig.tight_layout()
    out = os.path.join(OUT_DIR, 'fig10_ym_fss.pdf')
    fig.savefig(out, bbox_inches='tight'); plt.close(fig)
    print('Saved:', out)


def make_fig11_mcrg():
    beta = np.array([0.40, 0.80, 1.20, 1.60, 2.00, 2.50, 3.20, 4.20, 5.50])
    w1 = np.array([0.0238, 0.0534, 0.1047, 0.2895, 0.4273, 0.5383, 0.6323, 0.7147, 0.7807])
    w1_se = np.array([0.0008, 0.0008, 0.0013, 0.0026, 0.0014, 0.0016, 0.0010, 0.0008, 0.0008])
    w2 = np.array([0.0002, 0.0057, 0.0186, 0.1081, 0.2191, 0.3261, 0.4268, 0.5313, 0.6230])
    w2_se = np.array([0.0013, 0.0015, 0.0015, 0.0032, 0.0024, 0.0027, 0.0020, 0.0015, 0.0014])
    sigma = np.array([4.8113, 2.2446, 1.7274, 0.9848, 0.6678, 0.5014, 0.3930, 0.2965, 0.2257])
    dbeta = np.array([0.3967, 0.7048, 0.8869, 0.3926, 0.5523, 0.7939, 1.2014, 1.7316, 2.3698])

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8))
    ax = axes[0]
    ax.errorbar(beta, w1, yerr=w1_se, fmt='o-', color='#0f766e', lw=1.9, ms=5, capsize=2.5,
                label=r'$\langle W_1\rangle$ (4-link diamond, $A=1$)')
    ax.errorbar(beta, w2, yerr=w2_se, fmt='s-', color='#2563eb', lw=1.9, ms=5, capsize=2.5,
                label=r'$\langle W_2\rangle$ (6-link fused loop, $A=2$)')
    ax.set_xlabel(r'Bare coupling $\beta$ (local 3+1 $\mathbb{Z}[\tau]^4$ action)')
    ax.set_ylabel(r'Wilson loop expectation $\langle W\rangle$')
    ax.set_ylim(-0.04, 0.90)
    ax.set_title(r'(a) Fundamental ($A=1$) vs fused ($A=2$) Wilson loops')
    ax2 = ax.twinx()
    ax2.semilogy(beta, sigma, 'd--', color='#b45309', lw=1.6, ms=5,
                 label=r'$\sigma_{\mathrm{eff}} = -\ln(W_2/W_1)$')
    ax2.set_ylabel(r'Effective tension $\sigma_{\mathrm{eff}}(\beta)$ (log)', color='#b45309')
    ax2.set_ylim(0.12, 10.0); ax2.grid(False)
    l1, lb1 = ax.get_legend_handles_labels(); l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc='center right', frameon=True, framealpha=0.92, fontsize=7.5)

    ax = axes[1]
    ax.axhline(0.0, color='#dc2626', lw=1.3, ls='--', label=r'IR fixed-point boundary $\Delta\beta = 0$')
    ax.fill_between(beta, 0.0, dbeta, color='#10b981', alpha=0.14)
    ax.plot(beta, dbeta, 'o-', color='#047857', lw=2.1, ms=6,
            label=r'Crystal MCRG flow $\Delta\beta(\beta) = \beta - \beta_{\mathrm{eff}}(\beta)$')
    ax.set_xlabel(r'Bare coupling $\beta$')
    ax.set_ylabel(r'RG coupling shift $\Delta\beta(\beta)$')
    ax.set_ylim(-0.18, 2.65)
    ax.set_title(r'(b) Numerical test of Open Lemma 1: $\Delta\beta(\beta) > 0$ (9/9)')
    ax.annotate('Minimum at crossover ($\\beta=1.60$):\n$\\min\\Delta\\beta = +0.3926 \\gg 0$',
                xy=(1.60, 0.3926), xytext=(2.15, 0.14),
                arrowprops=dict(arrowstyle='->', color='#047857', lw=1.2),
                fontsize=7.8, color='#065f46',
                bbox=dict(boxstyle='round,pad=0.25', fc='#ecfdf5', ec='#6ee7b7'))
    ax.legend(loc='upper left', frameon=True, framealpha=0.92, fontsize=7.8)

    fig.tight_layout()
    out = os.path.join(OUT_DIR, 'fig11_ym_mcrg_flow.pdf')
    fig.savefig(out, bbox_inches='tight'); plt.close(fig)
    print('Saved:', out)


def make_fig12_glueball():
    dt = np.array([0.0, 0.35, 0.70])
    c_005 = np.array([1.0, 0.0281, 0.0091])
    c_015 = np.array([1.0, 0.1102, 0.0743])
    c_030 = np.array([1.0, 0.0509, 0.0170])
    c_050 = np.array([1.0, 0.0719, 0.0651])

    betas_g = np.array([0.05, 0.15, 0.30, 0.50])
    mgap = np.array([10.344, 6.391, 8.625, 7.625])
    pmean = np.array([0.0035, 0.0086, 0.4594, 0.7140])

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.6))
    ax = axes[0]
    ax.semilogy(dt, c_005, 'o-', color='#7c3aed', lw=1.8, ms=5.5, label=r'$\beta=0.05$ ($\langle P\rangle=0.0035$)')
    ax.semilogy(dt, c_015, 's-', color='#2563eb', lw=1.8, ms=5.5, label=r'$\beta=0.15$ ($\langle P\rangle=0.0086$)')
    ax.semilogy(dt, c_030, '^-', color='#0f766e', lw=1.8, ms=5.5, label=r'$\beta=0.30$ ($\langle P\rangle=0.4594$)')
    ax.semilogy(dt, c_050, 'd-', color='#d97706', lw=1.8, ms=5.5, label=r'$\beta=0.50$ ($\langle P\rangle=0.7140$)')
    t_line = np.linspace(0, 0.72, 60)
    ax.semilogy(t_line, np.exp(-6.4 * t_line), 'k:', lw=1.2, label=r'Envelope $e^{-6.4\,\Delta t}$')
    ax.set_xlabel(r'Causal time separation $\Delta t$ (crystal units)')
    ax.set_ylabel(r'$|C_{0^{++}}(\Delta t) / C_{0^{++}}(0)|$ (log)')
    ax.set_ylim(4e-3, 1.8)
    ax.set_title(r'(a) Connected $0^{++}$ scalar glueball correlator')
    ax.legend(loc='upper right', frameon=True, framealpha=0.92, fontsize=7.5)

    ax = axes[1]
    bars = ax.bar(np.arange(len(betas_g)), mgap, width=0.52,
                  color=['#7c3aed', '#2563eb', '#0f766e', '#d97706'], alpha=0.86, edgecolor='#1e293b')
    ax.set_xticks(np.arange(len(betas_g)))
    ax.set_xticklabels([f"$\\beta={b:.2f}$\n($\\langle P\\rangle={p:.2f}$)" for b, p in zip(betas_g, pmean)])
    ax.set_ylabel(r'Effective mass gap $m_{0^{++}} = -\ln(C_1/C_0)/\Delta t$')
    ax.set_ylim(0, 12.2); ax.axhline(0.0, color='k', lw=0.8)
    ax.set_title(r'(b) Extracted $0^{++}$ mass gap across coupling regimes')
    for rect, val in zip(bars, mgap):
        ax.text(rect.get_x() + rect.get_width() / 2.0, val + 0.25, f'{val:.2f}',
                ha='center', va='bottom', fontsize=8.5, fontweight='bold')

    fig.tight_layout()
    out = os.path.join(OUT_DIR, 'fig12_ym_glueball.pdf')
    fig.savefig(out, bbox_inches='tight'); plt.close(fig)
    print('Saved:', out)


if __name__ == '__main__':
    make_fig10_fss()
    make_fig11_mcrg()
    make_fig12_glueball()

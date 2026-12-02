"""Выращивание 1–2 периодов таблицы Менделеева (Z=1..10: H, He, Li, Be, B, C, N, O, F, Ne)
и кривой химической связи V(R) = E(H₂, R) − 2E(H) прямо на антицепи 3+1 золотого кристалла (резольвента K⁻² + FCI).

Запуск: python goldlab/goldlab/scripts/periodic_table31.py
Также зарегистрирован как воспроизводимый опыт `periodic31` во вкладке «Опыты» Студии!
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))

from goldlab.instruments import resolvent
from goldlab.lab import orderworlds as OW

ELEMENTS = [
    ('H',  1, 0.80, False, 8, '1s¹'),
    ('He', 2, 0.70, False, 8, '1s²'),
    ('Li', 3, 0.50, True,  8, '1s² 2s¹'),
    ('Be', 4, 0.45, True,  8, '1s² 2s²'),
    ('B',  5, 0.40, True,  8, '1s² 2s² 2p¹'),
    ('C',  6, 0.35, True,  8, '1s² 2s² 2p²'),
    ('N',  7, 0.30, True,  8, '1s² 2s² 2p³'),
    ('O',  8, 0.25, True,  8, '1s² 2s² 2p⁴'),
    ('F',  9, 0.22, True,  7, '1s² 2s² 2p⁵'),
    ('Ne', 10, 0.20, True, 7, '1s² 2s² 2p⁶'),
]


def run_periodic_table():
    t0 = time.perf_counter()
    W = OW._load_w31()
    elems_out = []
    for sym, Z, al, hier, nb, conf in ELEMENTS:
        ts = time.perf_counter()
        B, Es = resolvent.atom_fci(W, 1.0, al, Z=Z, N=Z, nb=nb, nroots=1, hierarchy=hier, ncore=2)
        elems_out.append((sym, Z, conf, al, float(B), time.perf_counter() - ts))

    bond_out = []
    for Rr in (1.0, 1.4, 1.9, 2.5, 3.25, 4.25):
        dEs, dEt, Ract = resolvent.h2_binding(W, 1.0, 0.8, Rsep=Rr, nb=8, nroots=2)
        bond_out.append((float(Ract), float(dEs), float(dEt)))
    return elems_out, bond_out, time.perf_counter() - t0


def main() -> int:
    elems_out, bond_out, dt = run_periodic_table()
    print('=' * 86)
    print('  ТАБЛИЦА МЕНДЕЛЕЕВА (Z=1..10: H..Ne) И КРИВАЯ СВЯЗИ H₂ НА 3+1 КРИСТАЛЛЕ (K⁻² + FCI)')
    print('=' * 86)
    for sym, Z, conf, al, B, t_e in elems_out:
        print(f'  ELEM Z={Z:2d} sym={sym:2s} conf={conf:11s} al={al:.2f} B={B:.4f} t={t_e:.2f}s')
    print('-' * 86)
    for Ract, dEs, dEt in bond_out:
        print(f'  BOND R={Ract:.2f} singlet={dEs:+.4f} triplet={dEt:+.4f}')
    r_min, e_min, _ = min(bond_out, key=lambda x: x[1])
    print(f'  SUMMARY n_ok={len(elems_out)} B_H={elems_out[0][4]:.4f} B_C={elems_out[5][4]:.4f} B_O={elems_out[7][4]:.4f} B_Ne={elems_out[9][4]:.4f} R_eq={r_min:.2f} dE_min={e_min:+.4f} total={dt:.2f}s')
    print('=' * 86)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

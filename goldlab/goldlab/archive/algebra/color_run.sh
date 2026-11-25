#!/bin/bash
# Цвет-1+1: тяжёлый мезон (m = 1, g = 0.2, σ = (π/2)g² = 0.0628), N = 3: синглет σ, октет −σ/8. Мир ρ = 8, L = 16.
cd /home/claude/code/algebra
r=$(RHO=8 LL=16 KE=0 VTX=const V0=0.05 VF=1j timeout 6000 python pair_nopair11.py 2>&1 | grep "одна мода" | sed -E 's/.*\(([+-][0-9.]+)\).*/\1/' | tr '\n' ' ')
WS=$(python -c "a,b='$r'.split(); print('%.4f'%((float(b)-float(a))/0.05))"); echo "const: $r  Уорд: $WS"
for f in 0.0628 -0.00785; do echo "F=$f"; RHO=8 LL=16 KE=0 WS=$WS VTX=inc VF=1j FF=$f ONS=1 timeout 6000 python pair_nopair11.py 2>&1 | grep -E "мир|свободные|одна мода"; done
CLEAN=1 python pair_emulate.py 1.0 1.0 0.0628 16 192

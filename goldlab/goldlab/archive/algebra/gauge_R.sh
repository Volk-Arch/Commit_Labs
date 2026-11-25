echo "## R=5 F64"; RHO=1 RC=5 M=1.0 AE=0.3 HW=18 python he_single4.py 2>&1 | grep "калибровка (\|E0 ("
echo "## R=5 F32"; F32=1 RHO=1 RC=5 M=1.0 AE=0.3 HW=18 python he_single4.py 2>&1 | grep "калибровка (\|E0 ("
echo "## R=6 F32"; F32=1 RHO=1 RC=6 M=1.0 AE=0.3 HW=18 python he_single4.py 2>&1 | grep "калибровка (\|E0 (\|N="

for RHO in 1 2; do
  echo "######## ρ=$RHO R=4 H=18"
  RHO=$RHO RC=4 M=1.0 HW=18 python ward_free.py 2>&1 | grep -v "^N="
  RHO=$RHO RC=4 M=1.0 AE=0.3 HW=18 python he_single4.py 2>&1 | grep "калибровка (\|E0 ("
done

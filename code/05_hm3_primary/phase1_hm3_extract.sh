#!/bin/bash
set -euo pipefail
PKG=/data1/LBX/pancreas_age/Results/swin3d_kl_reg_0801/APAG_results_package_1202
PGEN=/data1/LBX/pancreas_dataset/out_pgen
PLINK2=/nas_3/LBX/Pancreas_age/utils/plink2
KEEP=$PKG/00_inputs/prs_analysis/keep_all.id
OUT=$PKG/step1_hm3
HM3=$PKG/00_inputs/reference/w_hm3.snplist
mkdir -p "$OUT" "$PKG/logs"
run_one() {
  c=$1
  affinity 2>/dev/null || true
  "$PLINK2" --pfile "${PGEN}/ukb22828_c${c}_b0_v3" --keep "$KEEP" --extract "$HM3" --make-pgen --threads 4 --out "${OUT}/step1_chr${c}" > "$PKG/logs/hm3_extract_chr${c}.log" 2>&1
  echo done $c
}
export -f run_one
export PKG PGEN PLINK2 KEEP OUT HM3
seq 1 22 | xargs -P 8 -I{} bash -c 'run_one "$@"' _ {}
for c in $(seq 1 22); do echo "${OUT}/step1_chr${c}"; done > "${OUT}/step1.list"
"$PLINK2" --pmerge-list "${OUT}/step1.list" --make-pgen --threads 16 --out "${OUT}/hm3_all" > "$PKG/logs/hm3_merge.log" 2>&1
echo "HM3_VARIANTS=$(wc -l < ${OUT}/hm3_all.pvar)"

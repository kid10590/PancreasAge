#!/bin/bash
set -euo pipefail

PKG=/data1/LBX/pancreas_age/Results/swin3d_kl_reg_0801/APAG_results_package_1202
PGEN=/data1/LBX/pancreas_dataset/out_pgen
PLINK2=/nas_3/LBX/Pancreas_age/utils/plink2
HQ=$PKG/00_inputs/gwas_qc
KEEP=$PKG/00_inputs/prs_analysis/keep_all.id
OUT=$PKG/step1_pruned
LOGDIR=$PKG/logs
mkdir -p "$OUT" "$LOGDIR"

THREADS=8
R2=0.5
KB=500

run_one() {
  c=$1
  echo "[$(date)] chr${c} prune start"
  "$PLINK2" \
    --pfile "${PGEN}/ukb22828_c${c}_b0_v3" \
    --keep "$KEEP" \
    --extract "${HQ}/hq_snps_chr${c}.snplist" \
    --indep-pairwise "${KB}kb" "$R2" \
    --threads "$THREADS" \
    --out "${OUT}/chr${c}_prune" \
    > "${LOGDIR}/prune_chr${c}.log" 2>&1
  "$PLINK2" \
    --pfile "${PGEN}/ukb22828_c${c}_b0_v3" \
    --keep "$KEEP" \
    --extract "${OUT}/chr${c}_prune.prune.in" \
    --make-pgen \
    --threads "$THREADS" \
    --out "${OUT}/step1_chr${c}" \
    >> "${LOGDIR}/prune_chr${c}.log" 2>&1
  echo "[$(date)] chr${c} prune done: $(wc -l < "${OUT}/chr${c}_prune.prune.in") variants"
}

export -f run_one
export PKG PGEN PLINK2 HQ KEEP OUT LOGDIR THREADS R2 KB

seq 1 22 | xargs -P 4 -I{} bash -c 'run_one "$@"' _ {}

for c in $(seq 1 22); do
  echo "${OUT}/step1_chr${c}"
done > "${OUT}/step1.list"

"$PLINK2" \
  --pmerge-list "${OUT}/step1.list" \
  --make-pgen \
  --threads 16 \
  --out "${OUT}/step1_all" \
  > "${LOGDIR}/merge_step1.log" 2>&1

echo "[$(date)] merge done"
"$PLINK2" --pfile "${OUT}/step1_all" --freq --threads 8 --out "${OUT}/step1_all_freq" >> "${LOGDIR}/merge_step1.log" 2>&1
echo "TOTAL_PRUNED=$(cat "${OUT}"/chr*_prune.prune.in | wc -l)"
echo "MERGED_VARIANTS=$(wc -l < "${OUT}/step1_all.pvar")"

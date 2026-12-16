#!/bin/bash
set -euo pipefail

PKG=/data1/LBX/pancreas_age/Results/swin3d_kl_reg_0801/APAG_results_package_1202
REGENIE=/nas_3/LBX/Pancreas_age/utils/regenie/regenie_v4.1.3.gz_x86_64_Linux_mkl
PGEN=/data1/LBX/pancreas_dataset/out_pgen
HQ=$PKG/00_inputs/gwas_qc
PHENO=$PKG/00_inputs/gwas_inputs/phenotypes.txt
COV=$PKG/00_inputs/gwas_inputs/covariates_centered.cov
PHENO_COL=catb_delta_with_t1_bc_cole
COV_LIST=Sex,Age_c,Age2_c,Array,PC1,PC2,PC3,PC4,PC5,PC6,PC7,PC8,PC9,PC10
MODE=${1:-full}

if [ "$MODE" = "full" ]; then
  KEEP=$PKG/00_inputs/prs_analysis/keep_all.id
  OUT=$PKG/gwas_regenie_results
elif [ "$MODE" = "discovery" ]; then
  KEEP=$PKG/00_inputs/prs_analysis/keep_discovery.id
  OUT=$PKG/gwas_regenie_discovery
else
  echo "mode must be full or discovery"; exit 1
fi

mkdir -p "$OUT" "$PKG/logs"
PRED=$OUT/regenie_step1_v2_pred.list

run_one() {
  c=$1
  echo "[$(date)] chr${c} step2 start"
  "$REGENIE" \
    --step 2 \
    --pred "$PRED" \
    --pgen "${PGEN}/ukb22828_c${c}_b0_v3" \
    --phenoFile "$PHENO" \
    --covarFile "$COV" \
    --phenoCol "$PHENO_COL" \
    --covarColList "$COV_LIST" \
    --extract "${HQ}/hq_snps_chr${c}.snplist" \
    --keep "$KEEP" \
    --bsize 400 \
    --threads 8 \
    --gz \
    --out "${OUT}/gwas_chr${c}_v2" \
    > "$PKG/logs/regenie_step2_${MODE}_chr${c}.log" 2>&1
  echo "[$(date)] chr${c} step2 done"
}

export -f run_one
export PKG REGENIE PGEN HQ PHENO COV PHENO_COL COV_LIST KEEP OUT MODE PRED

seq 1 22 | xargs -P 6 -I{} bash -c 'run_one "$@"' _ {}
echo "[$(date)] step2 $MODE all chromosomes done"

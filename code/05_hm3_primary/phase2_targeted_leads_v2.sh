#!/bin/bash
set -euo pipefail

PKG=/data1/LBX/pancreas_age/Results/swin3d_kl_reg_0801/APAG_results_package_1202
REGENIE=/nas_3/LBX/Pancreas_age/utils/regenie/regenie_v4.1.3.gz_x86_64_Linux_mkl
PGEN=/data1/LBX/pancreas_dataset/out_pgen
PHENO=$PKG/00_inputs/gwas_inputs/phenotypes.txt
PHENO_COL=catb_delta_with_t1_bc_cole
LEADS=$PKG/gwas_regenie_test
COV_LIST_BASE=Sex,Age_c,Age2_c,Array,PC1,PC2,PC3,PC4,PC5,PC6,PC7,PC8,PC9,PC10

run_model() {
  MODEL=$1
  case "$MODEL" in
    disease) COV=$PKG/00_inputs/gwas_inputs/covariates_disease.cov; KEEP=$PKG/00_inputs/prs_analysis/keep_all.id; EXTRA=is_healthy ;;
    bmi) COV=$PKG/00_inputs/gwas_inputs/covariates_bmi.cov; KEEP=$PKG/00_inputs/prs_analysis/keep_all.id; EXTRA=bmi ;;
    disease_bmi) COV=$PKG/00_inputs/gwas_inputs/covariates_disease_bmi.cov; KEEP=$PKG/00_inputs/prs_analysis/keep_all.id; EXTRA=is_healthy,bmi ;;
    case) COV=$PKG/00_inputs/gwas_inputs/covariates_case.cov; KEEP=$PKG/00_inputs/prs_analysis/keep_all.id; EXTRA=is_case ;;
    healthy) COV=$PKG/00_inputs/gwas_inputs/covariates_centered.cov; KEEP=$PKG/00_inputs/prs_analysis/keep_healthy.id; EXTRA="" ;;
    *) echo "unknown model"; exit 1 ;;
  esac
  COV_LIST=$COV_LIST_BASE
  [ -n "$EXTRA" ] && COV_LIST="$COV_LIST,$EXTRA"
  OUT=$PKG/11_gwas_sensitivity/$MODEL/targeted
  mkdir -p "$OUT"
  PRED=$PKG/11_gwas_sensitivity/$MODEL/regenie_step1_v2_pred.list
  for c in 5 6 8 9 16 17; do
    "$REGENIE" --step 2 \
      --pred "$PRED" \
      --pgen "${PGEN}/ukb22828_c${c}_b0_v3" \
      --phenoFile "$PHENO" \
      --covarFile "$COV" \
      --phenoCol "$PHENO_COL" \
      --covarColList "$COV_LIST" \
      --extract "${LEADS}/full_leads_chr${c}.txt" \
      --keep "$KEEP" \
      --bsize 400 --threads 4 --gz \
      --out "${OUT}/gwas_chr${c}_lead" \
      > "$PKG/logs/targeted_${MODEL}_chr${c}.log" 2>&1 &
  done
  wait
  echo "[$(date)] $MODEL targeted done"
}

for m in "$@"; do run_model "$m"; done

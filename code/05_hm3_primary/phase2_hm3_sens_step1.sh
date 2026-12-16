#!/bin/bash
set -euo pipefail
PKG=/data1/LBX/pancreas_age/Results/swin3d_kl_reg_0801/APAG_results_package_1202
REGENIE=/nas_3/LBX/Pancreas_age/utils/regenie/regenie_v4.1.3.gz_x86_64_Linux_mkl
PGEN=/data1/LBX/pancreas_age/Results/swin3d_kl_reg_0801/APAG_work_1202/step1_hm3/hm3_all_qc
PHENO=$PKG/00_inputs/gwas_inputs/phenotypes.txt
COV=$PKG/00_inputs/gwas_inputs/covariates_centered.cov
BASE=Sex,Age_c,Age2_c,Array,PC1,PC2,PC3,PC4,PC5,PC6,PC7,PC8,PC9,PC10
MODEL=${1:?model}
case "$MODEL" in
 disease) COV=$PKG/00_inputs/gwas_inputs/covariates_disease.cov; KEEP=$PKG/00_inputs/prs_analysis/keep_all.id; LIST="$BASE,is_healthy" ;;
 bmi) COV=$PKG/00_inputs/gwas_inputs/covariates_bmi.cov; KEEP=$PKG/00_inputs/prs_analysis/keep_all.id; LIST="$BASE,bmi" ;;
 disease_bmi) COV=$PKG/00_inputs/gwas_inputs/covariates_disease_bmi.cov; KEEP=$PKG/00_inputs/prs_analysis/keep_all.id; LIST="$BASE,is_healthy,bmi" ;;
 case) COV=$PKG/00_inputs/gwas_inputs/covariates_case.cov; KEEP=$PKG/00_inputs/prs_analysis/keep_all.id; LIST="$BASE,is_case" ;;
 healthy) COV=$PKG/00_inputs/gwas_inputs/covariates_centered.cov; KEEP=$PKG/00_inputs/prs_analysis/keep_healthy.id; LIST="$BASE" ;;
 *) echo "unknown model"; exit 1 ;;
esac
OUT=$PKG/11_gwas_sensitivity_hm3/$MODEL
mkdir -p "$OUT" "$PKG/logs"
"$REGENIE" --step 1 --pgen "$PGEN" --phenoFile "$PHENO" --covarFile "$COV" \
  --phenoCol catb_delta_with_t1_bc_cole --covarColList "$LIST" --keep "$KEEP" \
  --bsize 1000 --force-step1 --lowmem --lowmem-prefix "$OUT/regenie_lowmem" \
  --threads 16 --gz --out "$OUT/regenie_step1_hm3" \
  > "$PKG/logs/hm3_sens_step1_${MODEL}.log" 2>&1
echo "[$(date)] $MODEL hm3 step1 done"

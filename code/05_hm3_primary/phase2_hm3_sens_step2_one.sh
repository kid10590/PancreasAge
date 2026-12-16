#!/bin/bash
set -euo pipefail
PKG=/data1/LBX/pancreas_age/Results/swin3d_kl_reg_0801/APAG_results_package_1202
REGENIE=/nas_3/LBX/Pancreas_age/utils/regenie/regenie_v4.1.3.gz_x86_64_Linux_mkl
PGEN=/data1/LBX/pancreas_dataset/out_pgen
HQ=$PKG/00_inputs/gwas_qc
PHENO=$PKG/00_inputs/gwas_inputs/phenotypes.txt
BASE=Sex,Age_c,Age2_c,Array,PC1,PC2,PC3,PC4,PC5,PC6,PC7,PC8,PC9,PC10
c=$1; MODEL=$2
case "$MODEL" in
 disease) COV=$PKG/00_inputs/gwas_inputs/covariates_disease.cov; KEEP=$PKG/00_inputs/prs_analysis/keep_all.id; LIST="$BASE,is_healthy" ;;
 bmi) COV=$PKG/00_inputs/gwas_inputs/covariates_bmi.cov; KEEP=$PKG/00_inputs/prs_analysis/keep_all.id; LIST="$BASE,bmi" ;;
 disease_bmi) COV=$PKG/00_inputs/gwas_inputs/covariates_disease_bmi.cov; KEEP=$PKG/00_inputs/prs_analysis/keep_all.id; LIST="$BASE,is_healthy,bmi" ;;
 case) COV=$PKG/00_inputs/gwas_inputs/covariates_case.cov; KEEP=$PKG/00_inputs/prs_analysis/keep_all.id; LIST="$BASE,is_case" ;;
 healthy) COV=$PKG/00_inputs/gwas_inputs/covariates_centered.cov; KEEP=$PKG/00_inputs/prs_analysis/keep_healthy.id; LIST="$BASE" ;;
 *) echo "unknown"; exit 1 ;;
esac
OUT=$PKG/11_gwas_sensitivity_hm3/$MODEL
PRED=$OUT/regenie_step1_hm3_pred.list
"$REGENIE" --step 2 --pred "$PRED" --pgen "${PGEN}/ukb22828_c${c}_b0_v3" --phenoFile "$PHENO" --covarFile "$COV" --phenoCol catb_delta_with_t1_bc_cole --covarColList "$LIST" --extract "${HQ}/hq_snps_chr${c}.snplist" --keep "$KEEP" --bsize 400 --threads 8 --gz --out "${OUT}/gwas_chr${c}_hm3" > "$PKG/logs/hm3_sens_step2_${MODEL}_chr${c}.log" 2>&1
echo done $c

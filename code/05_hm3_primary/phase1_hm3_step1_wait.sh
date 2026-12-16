#!/bin/bash
set -euo pipefail
PKG=/data1/LBX/pancreas_age/Results/swin3d_kl_reg_0801/APAG_results_package_1202
REGENIE=/nas_3/LBX/Pancreas_age/utils/regenie/regenie_v4.1.3.gz_x86_64_Linux_mkl
PGEN=$PKG/step1_hm3/hm3_all_qc
PHENO=$PKG/00_inputs/gwas_inputs/phenotypes.txt
COV=$PKG/00_inputs/gwas_inputs/covariates_centered.cov
COV_LIST=Sex,Age_c,Age2_c,Array,PC1,PC2,PC3,PC4,PC5,PC6,PC7,PC8,PC9,PC10
while [ ! -f "${PGEN}.pvar" ]; do sleep 60; done
mkdir -p "$PKG/gwas_regenie_hm3_results" "$PKG/gwas_regenie_hm3_discovery" "$PKG/logs"
for MODE in full discovery; do
  if [ "$MODE" = "full" ]; then KEEP=$PKG/00_inputs/prs_analysis/keep_all.id; OUT=$PKG/gwas_regenie_hm3_results; else KEEP=$PKG/00_inputs/prs_analysis/keep_discovery.id; OUT=$PKG/gwas_regenie_hm3_discovery; fi
  "$REGENIE" --step 1 --pgen "$PGEN" --phenoFile "$PHENO" --covarFile "$COV" \
    --phenoCol catb_delta_with_t1_bc_cole --covarColList "$COV_LIST" --keep "$KEEP" \
    --bsize 1000 --force-step1 --lowmem --lowmem-prefix "$OUT/regenie_lowmem" --threads 32 --gz \
    --out "$OUT/regenie_step1_hm3" > "$PKG/logs/regenie_hm3_step1_${MODE}.log" 2>&1
done
python3 "$PKG/code_1202/phase1_validate_step1.py" --pred-list "$PKG/gwas_regenie_hm3_results/regenie_step1_hm3_pred.list" --keep "$PKG/00_inputs/prs_analysis/keep_all.id" --out "$PKG/logs/phase1_hm3_validation_full.txt" > "$PKG/logs/phase1_hm3_validation_full.out" 2>&1 || true
python3 "$PKG/code_1202/phase1_validate_step1.py" --pred-list "$PKG/gwas_regenie_hm3_discovery/regenie_step1_hm3_pred.list" --keep "$PKG/00_inputs/prs_analysis/keep_discovery.id" --out "$PKG/logs/phase1_hm3_validation_discovery.txt" > "$PKG/logs/phase1_hm3_validation_discovery.out" 2>&1 || true
echo done > "$PKG/logs/phase1_hm3_step1.done"

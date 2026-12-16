#!/bin/bash
set -euo pipefail

PKG=/data1/LBX/pancreas_age/Results/swin3d_kl_reg_0801/APAG_results_package_1202
REGENIE=/nas_3/LBX/Pancreas_age/utils/regenie/regenie_v4.1.3.gz_x86_64_Linux_mkl
PGEN=$PKG/step1_pruned/step1_all
PHENO=$PKG/00_inputs/gwas_inputs/phenotypes.txt
COV=$PKG/00_inputs/gwas_inputs/covariates_centered.cov
PHENO_COL=catb_delta_with_t1_bc_cole
COV_LIST=Sex,Age_c,Age2_c,Array,PC1,PC2,PC3,PC4,PC5,PC6,PC7,PC8,PC9,PC10
THREADS=32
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
echo "[$(date)] step1 $MODE start"
"$REGENIE" \
  --step 1 \
  --pgen "$PGEN" \
  --phenoFile "$PHENO" \
  --covarFile "$COV" \
  --phenoCol "$PHENO_COL" \
  --covarColList "$COV_LIST" \
  --keep "$KEEP" \
  --bsize 1000 \
  --lowmem \
  --lowmem-prefix "$OUT/regenie_lowmem_v2" \
  --threads "$THREADS" \
  --gz \
  --out "$OUT/regenie_step1_v2" \
  > "$PKG/logs/regenie_step1_v2_${MODE}.log" 2>&1
echo "[$(date)] step1 $MODE done"

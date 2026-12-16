#!/bin/bash
set -euo pipefail

PKG=/data1/LBX/pancreas_age/Results/swin3d_kl_reg_0801/APAG_results_package_1202
REGENIE=/nas_3/LBX/Pancreas_age/utils/regenie/regenie_v4.1.3.gz_x86_64_Linux_mkl
PGEN=/data1/LBX/pancreas_dataset/out_pgen
HQ=$PKG/00_inputs/gwas_qc
PHENO=$PKG/00_inputs/gwas_inputs/phenotypes.txt
PHENO_COL=catb_delta_with_t1_bc_cole
BASE_COV=Sex,Age_c,Age2_c,Array,PC1,PC2,PC3,PC4,PC5,PC6,PC7,PC8,PC9,PC10
MODEL=${1:?model}

case "$MODEL" in
  disease) COV=$PKG/00_inputs/gwas_inputs/covariates_disease.cov; KEEP=$PKG/00_inputs/prs_analysis/keep_all.id; COV_LIST="$BASE_COV,is_healthy" ;;
  bmi) COV=$PKG/00_inputs/gwas_inputs/covariates_bmi.cov; KEEP=$PKG/00_inputs/prs_analysis/keep_all.id; COV_LIST="$BASE_COV,bmi" ;;
  disease_bmi) COV=$PKG/00_inputs/gwas_inputs/covariates_disease_bmi.cov; KEEP=$PKG/00_inputs/prs_analysis/keep_all.id; COV_LIST="$BASE_COV,is_healthy,bmi" ;;
  case) COV=$PKG/00_inputs/gwas_inputs/covariates_case.cov; KEEP=$PKG/00_inputs/prs_analysis/keep_all.id; COV_LIST="$BASE_COV,is_case" ;;
  healthy) COV=$PKG/00_inputs/gwas_inputs/covariates_centered.cov; KEEP=$PKG/00_inputs/prs_analysis/keep_healthy.id; COV_LIST="$BASE_COV" ;;
  *) echo "unknown model $MODEL"; exit 1 ;;
esac

OUT=$PKG/11_gwas_sensitivity/$MODEL
mkdir -p "$OUT" "$PKG/logs"

echo "[$(date)] $MODEL step1 start"
"$REGENIE" --step 1 \
  --pgen "$PKG/step1_pruned/step1_all" \
  --phenoFile "$PHENO" \
  --covarFile "$COV" \
  --phenoCol "$PHENO_COL" \
  --covarColList "$COV_LIST" \
  --keep "$KEEP" \
  --bsize 1000 \
  --lowmem \
  --lowmem-prefix "$OUT/regenie_lowmem" \
  --threads 24 \
  --gz \
  --out "$OUT/regenie_step1_v2" \
  > "$PKG/logs/regenie_step1_v2_${MODEL}.log" 2>&1
echo "[$(date)] $MODEL step1 done"
if [ "${STEP1_ONLY:-0}" = "1" ]; then echo "[$(date)] $MODEL step1-only exit"; exit 0; fi

PRED=$OUT/regenie_step1_v2_pred.list

run_one() {
  c=$1
  echo "[$(date)] $MODEL chr${c} step2 start"
  "$REGENIE" --step 2 \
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
    --out "${OUT}/gwas_chr${c}" \
    > "$PKG/logs/regenie_step2_${MODEL}_chr${c}.log" 2>&1
  echo "[$(date)] $MODEL chr${c} step2 done"
}

export -f run_one
export PKG REGENIE PGEN HQ PHENO PHENO_COL COV_LIST COV KEEP OUT MODEL PRED

seq 1 22 | xargs -P 6 -I{} bash -c 'run_one "$@"' _ {}
echo "[$(date)] $MODEL all chromosomes done"

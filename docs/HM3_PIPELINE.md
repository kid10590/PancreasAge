# HM3 primary GWAS and downstream analyses

## Primary GWAS
- **Step 1**: REGENIE v4.1.3 with 1,217,813 HapMap 3 (HM3) variants across autosomes, leave-one-chromosome-out (LOCO) predictors.
- **Step 2**: 9,361,177 quality-controlled variants (additive model).
- Covariates: sex, chronological age, age squared, genotyping-array batch, first 10 genetic principal components.
- Full analysis: 580 significant variants (P < 5e-8), 11 lead loci, lambda GC = 1.0792.
- Discovery (n=37,571): 382 significant / 6 lead / lambda GC = 1.0685.
- Independent test (n=16,102): 6/6 discovery leads direction-concordant; 3/6 Bonferroni replicated.

## Sensitivity analyses
- 550,001 common SNPs (25,000 per autosome) randomly sampled from QC-passing high-quality variants for Step 1; full Step 2 pipeline.
- Disease-status, BMI, disease+BMI, case-status, and healthy-only models using HM3 Step 1 + full Step 2.

## Downstream results generated from HM3
- PRS: discovery beta=0.2318, P=1.0e-44, delta R2=0.52%; test beta=0.1513, P=1.72e-9, delta R2=0.22%.
- PRS mediation: full PRS ab=0.0189 (95% CI 0.0109-0.0282); no-CTRB ab=0.0185 (0.0105-0.0278).
- PheWAS: 567 phenotypes; no Bonferroni/FDR-significant associations.
- MR: HM3 strict instruments (r2 < 0.001, 10 Mb); primary FinnGen R12 3 IV, IVW OR=1.186 (0.928-1.514), P=0.173, Cochran Q P=6.92e-14; MR-RAPS OR=1.274, P=8.13e-4; no robust causal evidence.
- LDSC: APAG h2=0.1022 (SE 0.0108); rg with DIAMANTE 2022 EUR T2D=0.1678 (SE 0.0410), P=4.31e-5.
- Colocalization: CTRB PP.H4=0.9856; ABO PP.H4=0.0016 (ABO lead absent from FinnGen R12 extract).
- Unchanged analyses: model training/external validation, prevalent disease associations, Cox incident disease, SYSUFAH obesity, SNP mediation (rs72802342 -> APAG -> diabetes).

## Scripts
- `code/05_hm3_primary/phase1_hm3_*`: HM3 extraction, Step 1/Step 2 launch scripts.
- `code/05_hm3_primary/phase2_*`: full model summary, replication, sensitivity models, lead persistence.
- `code/05_hm3_primary/phase4_mr_*`: HM3 strict MR and multi-outcome MR.
- `code/05_hm3_primary/phase6_coloc_hm3.py`: HM3 colocalization.
- `code/04_figures/make_hm3_figures.py`: Figure 7, Figure 8 (base build) and Supplementary Fig. 7-9.
- `code/04_figures/make_hm3_fig8_v2.py`: final Figure 8 layout.
- `code/04_figures/make_hm3_supp7_v2.py`: final Supplementary Fig. 7 layout.

## Reproducibility notes
- Raw UK Biobank genotypes, individual-level phenotypes, model weights, and third-party summary statistics are not distributed in this repository.
- Set environment variables/paths used by the scripts; `code/common/paths.py` and the individual scripts read input/output roots from environment or local configuration.
- Model weights are intentionally not included.

library(data.table)
library(TwoSampleMR)
suppressPackageStartupMessages(library(MRPRESSO))

pkg <- "/data1/LBX/pancreas_age/Results/swin3d_kl_reg_0801/APAG_results_package_1202"
exp_file <- file.path(pkg, "07_mr/regenie_hm3/apag_exposure_for_mr.csv.gz")
out_file <- file.path(pkg, "07_mr/outcomes/prepared/finngen_R12_T2D_leads.csv")
outdir <- file.path(pkg, "07_mr/regenie_hm3/finngen_R12_T2D_strict")
dir.create(outdir, showWarnings = FALSE, recursive = TRUE)

leads <- fread(file.path(pkg, "gwas_regenie_hm3_results/regenie_lead_loci_strict.csv"))
lead_ids <- as.character(leads$lead)
exp <- fread(exp_file)
exp <- as.data.frame(exp[exp$SNP %in% lead_ids, ])
exp <- format_data(exp, type = "exposure", snp_col = "SNP", beta_col = "beta",
                   se_col = "se", effect_allele_col = "effect_allele",
                   other_allele_col = "other_allele", eaf_col = "eaf",
                   pval_col = "pval", samplesize_col = "samplesize",
                   chr_col = "chr", pos_col = "pos")
out <- fread(out_file)
out <- as.data.frame(out)
out$samplesize.outcome <- 486367
out <- format_data(out, type = "outcome", snp_col = "SNP", beta_col = "beta",
                   se_col = "se", effect_allele_col = "effect_allele",
                   other_allele_col = "other_allele", eaf_col = "eaf",
                   pval_col = "pval", samplesize_col = "n",
                   chr_col = "chr", pos_col = "pos")
dat <- harmonise_data(exp, out, action = 2)
dat <- dat[dat$mr_keep, ]
fwrite(dat, file.path(outdir, "harmonised.csv"))

methods <- c("mr_ivw", "mr_egger_regression", "mr_weighted_median",
             "mr_weighted_mode")
res <- mr(dat, method_list = methods)
res$or <- exp(res$b); res$or_lci95 <- exp(res$b - 1.96 * res$se); res$or_uci95 <- exp(res$b + 1.96 * res$se)
fwrite(res, file.path(outdir, "mr_main_results.csv"))
print(res[, c("method", "nsnp", "b", "se", "pval", "or", "or_lci95", "or_uci95")])

het <- mr_heterogeneity(dat)
fwrite(het, file.path(outdir, "mr_heterogeneity.csv"))
pleio <- mr_pleiotropy_test(dat)
fwrite(pleio, file.path(outdir, "mr_pleiotropy.csv"))
loo <- mr_leaveoneout(dat)
fwrite(loo, file.path(outdir, "mr_leaveoneout.csv"))

presso <- tryCatch({
  mr_presso(BetaOutcome = "beta.outcome", BetaExposure = "beta.exposure",
            SdOutcome = "se.outcome", SdExposure = "se.exposure",
            OUTLIERtest = TRUE, DISTORTIONtest = TRUE, data = dat,
            NbDistribution = 5000, SignifThreshold = 0.05)
}, error = function(e) { cat("MR-PRESSO failed:", e$message, "\n"); NULL })
if (!is.null(presso)) {
  sink(file.path(outdir, "mr_presso.txt"))
  print(presso$`MR-PRESSO results`)
  sink()
}

dat$r.exposure <- get_r_from_pn(dat$pval.exposure, dat$samplesize.exposure)
dat$r.outcome <- get_r_from_pn(dat$pval.outcome, dat$samplesize.outcome)
steiger <- tryCatch(directionality_test(dat), error = function(e) NULL)
if (!is.null(steiger)) fwrite(steiger, file.path(outdir, "mr_steiger.csv"))

sink(file.path(outdir, "summary.txt"))
cat("FinnGen R12 T2D MR with new APAG exposure\n")
cat("Instruments in exposure:", length(lead_ids), "\n")
cat("Harmonised instruments:", nrow(dat), "\n")
print(dat[, c("SNP", "beta.exposure", "se.exposure", "beta.outcome", "se.outcome", "pval.outcome")])
cat("\nMain results:\n"); print(res[, c("method", "nsnp", "b", "se", "pval", "or", "or_lci95", "or_uci95")])
cat("\nHeterogeneity:\n"); print(het)
cat("\nPleiotropy:\n"); print(pleio)
if (!is.null(steiger)) { cat("\nSteiger:\n"); print(steiger) }
sink()
cat("done ->", outdir, "\n")

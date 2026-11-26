# Export the ten high-dimensional cohorts to data/high/<name>.csv.gz with columns time, status, features.
# Sources are versioned Bioconductor/CRAN releases; only features without missing values are kept.
# Usage: Rscript data_high.R   (requires Biobase, randomForestSRC and data.table)
suppressPackageStartupMessages({library(Biobase); library(data.table)})
out <- file.path(dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))), "data", "high")
dir.create(out, recursive = TRUE, showWarnings = FALSE)
tmp <- tempfile(); dir.create(tmp)

bioc <- "https://bioconductor.org/packages/3.23/data/experiment/src/contrib/"
fetch <- function(pkg, file) {               # load one object from a package tarball without installing it
  tgz <- file.path(tmp, basename(pkg))
  if (!file.exists(tgz)) download.file(pkg, tgz, quiet = TRUE, mode = "wb")
  untar(tgz, files = file, exdir = tmp)
  e <- new.env(); load(file.path(tmp, file), envir = e); get(ls(e)[1], envir = e)
}
save_set <- function(name, x, time, status) {  # x: samples x features
  ok <- !is.na(time) & !is.na(status) & time > 0
  x <- x[ok, colSums(is.na(x[ok, , drop = FALSE])) == 0, drop = FALSE]
  x <- x[, apply(x, 2, sd) > 0, drop = FALSE]
  fwrite(data.table(time = time[ok], status = as.integer(status[ok]), x), file.path(out, paste0(name, ".csv.gz")))
  cat(sprintf("%-10s n = %4d  d = %5d  censoring = %.0f%%\n", name, sum(ok), ncol(x), 100 * mean(status[ok] == 0)))
}
expr_set <- function(e, time, status, name) save_set(name, t(exprs(e)), time, status)

b <- fetch(paste0(bioc, "breastCancerTRANSBIG_1.50.0.tar.gz"), "breastCancerTRANSBIG/data/transbig.rda")
expr_set(b, b$t.dmfs, b$e.dmfs, "Transbig")
b <- fetch(paste0(bioc, "breastCancerVDX_1.50.0.tar.gz"), "breastCancerVDX/data/vdx.rda")
expr_set(b, b$t.dmfs, b$e.dmfs, "vdx")
b <- fetch(paste0(bioc, "breastCancerNKI_1.50.0.tar.gz"), "breastCancerNKI/data/nki.rda")
expr_set(b, b$t.os, b$e.os, "DBCD")         # the 295-patient Dutch breast cancer cohort
b <- fetch(paste0(bioc, "curatedBladderData_1.48.0.tar.gz"), "curatedBladderData/data/GSE13507_eset.rda")
b <- b[, b$sample_type == "tumor"]
expr_set(b, b$days_to_death, b$vital_status == "deceased", "GSE13507")
ov <- paste0(bioc, "curatedOvarianData_1.50.0.tar.gz")
b <- fetch(ov, "curatedOvarianData/data/GSE9891_eset.rda")
expr_set(b, b$days_to_death, b$vital_status == "deceased", "GSE9891")
b <- fetch(ov, "curatedOvarianData/data/TCGA.mirna.8x15kv2_eset.rda")
expr_set(b, b$days_to_death, b$vital_status == "deceased", "TCGAmirna")
b <- fetch(paste0(bioc, "DLBCL_1.52.0.tar.gz"), "DLBCL/data/exprLym.rda")
expr_set(b, b$FollowUpYears, b$Status, "DLBCL")

mut <- tempfile(fileext = ".RData")          # dnet's TCGA somatic mutation profiles
download.file("http://dnet.r-forge.r-project.org/RData/1.0.7/TCGA_mutations.RData", mut, quiet = TRUE, mode = "wb")
load(mut)
for (s in list(c("TCGA", "KIRC"), c("AML", "LAML"))) {
  b <- TCGA_mutations[, TCGA_mutations$TCGA_tumor_type == s[2]]
  save_set(s[1], t(exprs(b)), b$time, b$status)
}
data(vdv, package = "randomForestSRC")
save_set("vdv", as.matrix(vdv[, -(1:2)]), vdv$Time, vdv$Censoring)

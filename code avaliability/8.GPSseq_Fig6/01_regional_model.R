library(edgeR)
library(limma)
library(BiocParallel)
library(variancePartition)

args <- commandArgs(TRUE)
stopifnot(length(args) == 2)
inputs <- readRDS(args[1])
dge <- inputs$dge
metadata <- inputs$metadata
regions <- levels(metadata$BrainRegion)
output_dir <- args[2]
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
param <- SnowParam(4, "SOCK")
form <- ~ 0 + BrainRegion:Group + (1 | IndividualID)
vobj <- variancePartition::voomWithDreamWeights(dge, form, metadata, BPPARAM = param)

design <- model.matrix(~ 0 + BrainRegion:Group, metadata)
stopifnot(qr(design)$rank == ncol(design))
L_D <- matrix(
  0, nrow = ncol(design), ncol = length(regions),
  dimnames = list(colnames(design), regions)
)
for (br in regions) {
  L_D[paste0("BrainRegion", br, ":GroupMK"), br] <- 1
  L_D[paste0("BrainRegion", br, ":Groupsa"), br] <- -1
}

fitD <- variancePartition::dream(
  vobj, form, metadata, L = L_D,
  REML = TRUE, ddf = "Satterthwaite",
  hideErrorsInBackend = TRUE, BPPARAM = param
)
fitD <- eBayes(fitD, robust = TRUE)

T_D <- fitD$t[, regions, drop = FALSE]
LFC_D <- fitD$coefficients[, regions, drop = FALSE]

L_U <- L_D
for (br in regions) {
  other_regions <- setdiff(regions, br)
  L_U[, br] <- L_D[, br] - rowMeans(L_D[, other_regions, drop = FALSE])
}
stopifnot(max(abs(rowSums(L_U))) < 1e-10)

fitU <- variancePartition::dream(
  vobj, form, metadata, L = L_U,
  REML = TRUE, ddf = "Satterthwaite",
  hideErrorsInBackend = TRUE, BPPARAM = param
)
fitU <- eBayes(fitU, robust = TRUE)

T_U <- fitU$t[, regions, drop = FALSE]
LFC_U <- fitU$coefficients[, regions, drop = FALSE]
ok_coef_U <- rowSums(!is.finite(LFC_U)) == 0
stopifnot(max(abs(rowSums(LFC_U[ok_coef_U, , drop = FALSE]))) < 1e-6)

valid_D <- rowSums(!is.finite(T_D)) == 0 &
  rowSums(!is.finite(LFC_D)) == 0
T_D_clean <- T_D[valid_D, , drop = FALSE]
T_D_clean <- T_D_clean[apply(T_D_clean, 1, var) > 0, , drop = FALSE]

valid_U <- rowSums(!is.finite(T_U)) == 0 &
  rowSums(!is.finite(LFC_U)) == 0
T_U_clean <- T_U[valid_U, , drop = FALSE]
stopifnot(nrow(T_D_clean) >= 2, nrow(T_U_clean) >= 2)
stopifnot(all(apply(T_D_clean, 2, sd) > 0))

write.csv(T_D_clean, file.path(output_dir, "FitD_t_matrix_clean.csv"))
write.csv(T_U_clean, file.path(output_dir, "FitU_t_matrix_clean.csv"))

for (kind in c("FitD", "FitU")) {
  out_by_roi <- file.path(output_dir, paste0(kind, "_by_region"))
  dir.create(out_by_roi, recursive = TRUE, showWarnings = FALSE)
  fit_current <- if (kind == "FitD") fitD else fitU
  for (br in regions) {
    tt <- topTable(
      fit_current, coef = br, number = Inf, sort.by = "P"
    )
    tt <- data.frame(gene = rownames(tt), BrainRegion = br, tt, row.names = NULL)
    write.csv(tt, file.path(out_by_roi, paste0(kind, "_", br, "_all_genes.csv")),
              row.names = FALSE)
  }
}
bpstop(param)

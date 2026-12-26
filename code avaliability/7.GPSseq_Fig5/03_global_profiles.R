library(variancePartition)
args <- commandArgs(TRUE)
stopifnot(length(args) == 1)
out <- args[1]
x <- readRDS(file.path(out, "global.rds"))
res <- x$res
metadata <- x$metadata
regions <- levels(metadata$BrainRegion)
E <- x$vobj$E
candidate <- res$P.Value < 0.05 & abs(res$logFC) > 0.15
direction <- ifelse(res$logFC > 0, "up", "down")
for (label in c("up", "down")) {
  genes <- rownames(res)[candidate & direction == label]
  write.csv(data.frame(Gene = genes, res[genes, ]), file.path(out, paste0("global_", label, ".csv")),
            row.names = FALSE)
  changes <- vapply(regions, function(r) {
    here <- metadata$BrainRegion == r
    rowMeans(E[genes, here & metadata$Group == "MK", drop = FALSE]) -
      rowMeans(E[genes, here & metadata$Group == "sa", drop = FALSE])
  }, numeric(length(genes)))
  rownames(changes) <- genes
  write.csv(changes, file.path(out, paste0("ROI_logFC_", label, ".csv")))
}

extract_effects <- function(model) {
  slopes <- lme4::ranef(model)$BrainRegion
  sd <- attr(lme4::VarCorr(model)$BrainRegion, "stddev")[["GroupMK"]]
  conditional <- lme4::fixef(model)[["GroupMK"]] + slopes$GroupMK
  c(RegionalSlopeSD = sd, setNames(conditional, rownames(slopes)))
}

fits <- fitVarPartModel(
  x$vobj, ~ Group + (1 | IndividualID) + (1 + Group | BrainRegion), metadata,
  REML = TRUE, useWeights = TRUE, fxn = extract_effects,
  hideErrorsInBackend = TRUE, BPPARAM = BiocParallel::SnowParam(4, "SOCK")
)
if (is.null(names(fits))) {
  stopifnot(length(fits) == nrow(E))
  names(fits) <- rownames(E)
}
cols <- c("RegionalSlopeSD", regions)
valid <- vapply(fits, function(v) is.numeric(v) && all(is.finite(v[cols])), logical(1))
genes <- intersect(rownames(res), names(fits)[valid])
stopifnot(length(genes) > 1)
effects <- do.call(rbind, lapply(genes, function(g) fits[[g]][cols]))
rownames(effects) <- genes
idx <- match(genes, rownames(res))
sd <- effects[, "RegionalSlopeSD"]
high <- sd >= quantile(sd, 0.90)
category <- ifelse(candidate[idx], ifelse(high, "Combined", direction[idx]),
                   ifelse(high, "High heterogeneity", "Other"))
tab <- data.frame(Gene = genes, GlobalEffect = res$logFC[idx], P.Value = res$P.Value[idx],
                  RegionalSlopeSD = sd, Category = category)
write.csv(tab, file.path(out, "regional_heterogeneity.csv"), row.names = FALSE)
rho <- cor(abs(tab$GlobalEffect), sd, method = "spearman")
write.csv(data.frame(rho = rho), file.path(out, "slope_correlation.csv"), row.names = FALSE)
selected <- unlist(lapply(c("up", "down"), function(label) {
  i <- which(candidate[idx] & direction[idx] == label)
  head(i[order(-sd[i], -abs(tab$GlobalEffect[i]))], 20)
}))
write.csv(effects[selected, regions, drop = FALSE], file.path(out, "conditional_effects.csv"))

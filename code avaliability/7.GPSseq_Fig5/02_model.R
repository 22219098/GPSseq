library(edgeR)
library(limma)
library(BiocParallel)
library(variancePartition)

args <- commandArgs(TRUE)
stopifnot(length(args) == 2)
inputs <- readRDS(args[1])
dge <- inputs$dge
metadata <- inputs$metadata
output_dir <- args[2]
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
param <- SnowParam(4, "SOCK")
form <- ~ Group +
  (1 | IndividualID) +
  (1 + Group | BrainRegion)

vobj <- variancePartition::voomWithDreamWeights(
  dge, form, metadata, BPPARAM = param
)

fit <- variancePartition::dream(
  vobj, form, metadata,
  REML = TRUE, ddf = "Satterthwaite",
  hideErrorsInBackend = TRUE, BPPARAM = param
)
fit <- eBayes(fit, robust = TRUE)
stopifnot("GroupMK" %in% colnames(fit$coefficients))
res <- topTable(
  fit, coef = "GroupMK", number = Inf, sort.by = "P"
)
res <- res[is.finite(res$P.Value) & is.finite(res$logFC), , drop = FALSE]
write.csv(res, file.path(output_dir, "global.csv"))
saveRDS(list(metadata = metadata, vobj = vobj, res = res), file.path(output_dir, "global.rds"))

metadata$GroupNum <- as.numeric(metadata$Group == "MK")
form_vp <- ~ GroupNum +
  (1 | IndividualID) +
  (1 + GroupNum | BrainRegion)

vobj_vp <- variancePartition::voomWithDreamWeights(
  dge, form_vp, metadata, BPPARAM = param
)
vp <- variancePartition::fitExtractVarPartModel(
  vobj_vp, form_vp, metadata,
  REML = FALSE, hideErrorsInBackend = TRUE, BPPARAM = param
)
saveRDS(vp, file.path(output_dir, "vp.rds"))
bpstop(param)

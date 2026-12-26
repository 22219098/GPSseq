library(variancePartition)
library(org.Mm.eg.db)
args <- commandArgs(TRUE)
stopifnot(length(args) == 1)
out <- args[1]
components <- c("GroupNum", "BrainRegion", "BrainRegion.GroupNum", "IndividualID")
vp <- as.data.frame(readRDS(file.path(out, "vp.rds")))[, components]
total <- rowSums(vp)
ok <- is.finite(total) & total > 0
vp <- sweep(as.matrix(vp[ok, ]), 1, total[ok], "/")
sets <- list(
  Synaptic = c("GO:0010975", "GO:0051966", "GO:0050807", "GO:0050890"),
  Stress = c("GO:0098869", "GO:0061178", "GO:0009611", "GO:0097193")
)
go <- AnnotationDbi::select(org.Mm.eg.db, keys = unname(unlist(sets)),
                            keytype = "GOALL", columns = "SYMBOL")
fractions <- do.call(rbind, lapply(names(sets), function(label) {
  genes <- intersect(rownames(vp), go$SYMBOL[go$GOALL %in% sets[[label]]])
  data.frame(GeneSet = label, Gene = genes, vp[genes, , drop = FALSE])
}))
tests <- do.call(rbind, lapply(names(sets), function(label) {
  x <- fractions[fractions$GeneSet == label, ]
  do.call(rbind, lapply(components[-3], function(component) {
    test <- wilcox.test(x$BrainRegion.GroupNum, x[[component]], paired = TRUE)
    data.frame(GeneSet = label, Comparator = component, P = test$p.value)
  }))
}))
tests$FDR <- p.adjust(tests$P, "BH")
write.csv(fractions, file.path(out, "variance_fractions.csv"), row.names = FALSE)
write.csv(tests, file.path(out, "variance_tests.csv"), row.names = FALSE)

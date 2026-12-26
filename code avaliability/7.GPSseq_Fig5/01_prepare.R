args <- commandArgs(TRUE)
stopifnot(length(args) == 3)
raw <- read.csv(args[1], check.names = FALSE, row.names = NULL)
count <- as.matrix(raw[, -1, drop = FALSE])
stopifnot(is.numeric(count), all(is.finite(count)), all(count >= 0), all(count == round(count)),
          !anyDuplicated(colnames(count)), !anyNA(raw[[1]]), all(nzchar(raw[[1]])))
count <- rowsum(count, raw[[1]], reorder = FALSE)
metadata <- read.csv(args[2], check.names = FALSE, colClasses = "character")
if (all(c("sample", "ROI", "animal_id") %in% names(metadata)) &&
    !all(c("Group", "BrainRegion", "IndividualID") %in% names(metadata))) {
  stopifnot(all(metadata$animal_id %in% c("sa1", "sa2", "sa3", "MK1", "MK2", "MK3")))
  metadata <- data.frame(IndividualID = metadata$animal_id, BrainRegion = metadata$ROI,
                         Group = sub("[1-3]$", "", metadata$animal_id), row.names = metadata$sample)
} else {
  rownames(metadata) <- metadata[[1]]
}
stopifnot(setequal(colnames(count), rownames(metadata)))
metadata <- metadata[colnames(count), c("BrainRegion", "Group", "IndividualID"), drop = FALSE]
stopifnot(!anyNA(metadata))
k <- metadata$BrainRegion != "Cg1_19"
count <- count[, k, drop = FALSE]
metadata <- metadata[k, , drop = FALSE]
regions <- sort(unique(metadata$BrainRegion))
stopifnot(length(regions) == 50, ncol(count) == 300, setequal(metadata$Group, c("sa", "MK")),
          all(table(metadata$BrainRegion, metadata$Group) == 3),
          all(table(metadata$IndividualID, metadata$BrainRegion) == 1),
          all(rowSums(table(metadata$IndividualID, metadata$Group) > 0) == 1))

filter_genes <- function(count, metadata) {
  regions <- unique(metadata$BrainRegion)
  animals <- unique(metadata$IndividualID)
  gene <- rownames(count)
  GE2 <- count >= 2
  SamplesCountGE2 <- rowSums(GE2)
  TotalCount <- rowSums(count)

  animal_support <- sapply(animals, function(a) {
    rowSums(GE2[, metadata$IndividualID == a, drop = FALSE]) > 0
  })
  AnimalsWithCountGE2 <- rowSums(animal_support)
  keep_floor <- SamplesCountGE2 >= 3 &
    TotalCount >= 10 &
    AnimalsWithCountGE2 >= 2

  is_mito <- grepl("^mt-", gene, ignore.case = TRUE)
  is_ribo <- grepl("^(Rpl|Rps|Mrpl|Mrps)", gene, ignore.case = TRUE)
  is_hb <- grepl("^Hb[ab]([0-9]|-|$)", gene, ignore.case = TRUE)
  prefix_remove <- is_mito | is_ribo | is_hb

  roi_sample_support <- sapply(regions, function(br) {
    rowSums(count[, metadata$BrainRegion == br, drop = FALSE] >= 1)
  })
  rownames(roi_sample_support) <- gene
  keep_by_region <- roi_sample_support >= 4
  ROI_support <- rowSums(keep_by_region)
  ROI_required <- ceiling(0.30 * length(regions))
  keep_expression <- ROI_support >= ROI_required
  keep <- keep_floor & !prefix_remove & keep_expression
  stopifnot(any(keep), all(colSums(count[keep, , drop = FALSE]) > 0))

  keep
}

keep <- filter_genes(count, metadata)
detected <- colSums(count[keep, , drop = FALSE] > 0)
ratio <- vapply(regions, function(r) {
  here <- metadata$BrainRegion == r
  mean(detected[here & metadata$Group == "MK"]) / mean(detected[here & metadata$Group == "sa"])
}, numeric(1))
selected <- metadata$BrainRegion %in% regions[is.finite(ratio) & ratio >= 0.8 & ratio <= 1.25]
count <- count[, selected, drop = FALSE]
metadata <- metadata[selected, , drop = FALSE]
stopifnot(ncol(count) == 288, length(unique(metadata$BrainRegion)) == 48)
metadata$Group <- factor(metadata$Group, levels = c("sa", "MK"))
metadata$BrainRegion <- droplevels(factor(metadata$BrainRegion))
metadata$IndividualID <- droplevels(factor(metadata$IndividualID))
contrasts(metadata$Group) <- contr.treatment(c("sa", "MK"), base = 1)

keep <- filter_genes(count, metadata)
dge <- edgeR::DGEList(counts = count[keep, , drop = FALSE])
dge <- edgeR::calcNormFactors(dge, method = "TMMwsp")
saveRDS(list(dge = dge, metadata = metadata), args[3])

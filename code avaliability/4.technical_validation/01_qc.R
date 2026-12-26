source('common.R')
a <- commandArgs(TRUE); stopifnot(length(a)==3)
m <- read_counts(a[1]); d <- metadata(a[2],m)
d$total_counts <- colSums(m); d$detected_genes <- colSums(m>0)
d$mito_fraction <- colSums(m[grepl('^mt-|^Mt-|^MT-',rownames(m)),,drop=FALSE])/d$total_counts
if(any(!is.finite(d$mito_fraction))) stop('Zero library')
if ("group" %in% names(d)) {
 if (anyNA(d$group) || any(!nzchar(d$group)) || length(unique(d$group)) != 2 ||
     any(table(d$ROI, d$group) != 3) || anyDuplicated(d[c("group","ROI","animal")])) {
   stop("Expected three animals in both groups for each ROI")
 }
 d$low_recovery <- with(d,total_counts<10000 & detected_genes<3000 & mito_fraction>0.25)
}
dir.create(a[3],recursive=TRUE,showWarnings=FALSE)
write.csv(d,file.path(a[3],'sample_qc.csv'),row.names=FALSE)
write.csv(data.frame(union_genes=sum(rowSums(m)>0),mean_genes=mean(d$detected_genes),sd_genes=sd(d$detected_genes)),file.path(a[3],'summary.csv'),row.names=FALSE)
if('group' %in% names(d)) {
 k <- aggregate(low_recovery~group+ROI,d,sum)
 write.csv(data.frame(ROI=unique(k$ROI[k$low_recovery>=2])),file.path(a[3],'excluded_roi.csv'),row.names=FALSE)
}

summarize_markers <- function(m) {
 sets <- c('DG','CA1','CA2','CA3')
 groups <- list(DG='DG', CA1=c('Superficial CA1','Deep CA1'),
 CA2='Deep CA2', CA3=c('Superficial CA3','Deep CA3'),
 BLA='BLA', ACA='ACA', `PL-ILA`='PL-ILA', Striatum='Striatum', MS='MS', VTA='VTA')
 stopifnot(setequal(rownames(m),unlist(groups,use.names=FALSE)),setequal(colnames(m),sets),!anyDuplicated(rownames(m)))
 s <- sapply(groups,function(g) colMeans(m[g,sets,drop=FALSE]))
 data.frame(marker_set=paste(sets,'marker set'),target_region=sets,s,check.names=FALSE)
}
write_marker_summary <- function(m,out) {
 s <- summarize_markers(m)
 write.csv(s,file.path(out,'marker_summary.csv'),row.names=FALSE)
 target <- vapply(seq_len(nrow(s)),function(i) s[[s$target_region[i]]][i],numeric(1))
 write.csv(data.frame(region=s$target_region,score=target),file.path(out,'target_scores.csv'),row.names=FALSE)
}

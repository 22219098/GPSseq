source('common.R')
a <- commandArgs(TRUE); stopifnot(length(a)==2)
expr <- read_counts(a[1]); stopifnot(all(colSums(expr)>0),ncol(expr)>1)
log_expr <- log2(sweep(expr,2,colSums(expr),'/')*1e6+1)
marker_sets <- list(
  DG = c(
    "Prox1", "Neurod1", "Calb1", "Tbr1", "Dock10", "Tdo2"
  ),
  CA1 = c(
    "Wfs1", "Fibcd1", "Ndst4", "Prss23", "Ccn3", "Cdh22","Nptx2"),
  CA2 = c(
    "Rgs14", "Amigo2", "Map3k15", "Necab2", "Sostdc1", "Adcy5"
  ),
  CA3 = c(
    "Grik4", "Iyd", "Dkk3","Cpne5", "Bok"
  )
)
marker_sets_present <- lapply(marker_sets,intersect,y=rownames(log_expr))
z_expr <- t(scale(t(log_expr))); z_expr[is.na(z_expr)] <- 0
score_mat <- sapply(marker_sets_present,function(gs) if(length(gs)) colMeans(z_expr[gs,,drop=FALSE]) else rep(NA_real_,ncol(expr)))
rownames(score_mat) <- colnames(expr)
dir.create(a[2],recursive=TRUE,showWarnings=FALSE)
write.csv(score_mat,file.path(a[2],'marker.csv'))
source('marker_summary.R')
write_marker_summary(score_mat,a[2])

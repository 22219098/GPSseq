source("../5.GPSseq_Fig3/common.R")
need(2)
library(msigdbr)
library(clusterProfiler)
params <- names(formals(msigdbr::msigdbr))
if("collection" %in% params) {
  sets <- msigdbr(species="Mus musculus",collection="C5",subcollection="GO:BP")
} else {
  sets <- msigdbr(species="Mus musculus",category="C5",subcategory="GO:BP")
}
term2gene <- unique(sets[,c("gs_name","gene_symbol")])
d <- read.csv(args[1],check.names=FALSE)
stopifnot(all(c("gene","logFC","LR") %in% names(d)))
x <- data.frame(gene=trimws(d$gene),score=sign(d$logFC)*d$LR)
x <- x[is.finite(x$score) & is.finite(d$logFC) & !is.na(x$gene) & nzchar(x$gene),]
x <- x[order(abs(x$score),decreasing=TRUE),]
x <- x[!duplicated(x$gene),]
stopifnot(nrow(x)>0,nrow(term2gene)>0)
set.seed(123)
ranked <- sort(setNames(x$score+rnorm(nrow(x),sd=1e-10),x$gene),decreasing=TRUE)
write.csv(data.frame(gene=names(ranked),score=as.numeric(ranked)),paste0(args[2],".ranks.csv"),row.names=FALSE)
res <- GSEA(geneList=ranked,TERM2GENE=term2gene,pvalueCutoff=1,minGSSize=10,verbose=TRUE)
saveRDS(res,args[2])
tab <- res@result
write.csv(tab,paste0(args[2],".all.csv"),row.names=FALSE)
write.csv(tab[is.finite(tab$pvalue)&tab$pvalue<.05,,drop=FALSE],
          paste0(args[2],".filtered.csv"),row.names=FALSE)

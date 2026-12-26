source("common.R"); need(2); mkdir(args[2]); mkdir(file.path(args[2],"all")); mkdir(file.path(args[2],"filtered"))
library(ReactomePA); library(clusterProfiler); library(org.Mm.eg.db)
for(f in files_csv(args[1])) {
 d <- read.csv(f,check.names=FALSE); stopifnot("gene" %in% names(d)); g <- unique(na.omit(as.character(d$gene)))
 res <- data.frame(ID=character(),Description=character(),pvalue=numeric(),p.adjust=numeric(),Count=integer(),geneID=character())
 if(length(g)>=3) {
  ids <- unique(suppressWarnings(bitr(g,fromType="SYMBOL",toType="ENTREZID",OrgDb=org.Mm.eg.db))$ENTREZID)
  if(length(ids)>=3) {
   e <- enrichPathway(gene=ids,organism="mouse",pvalueCutoff=1,qvalueCutoff=1,readable=TRUE)
   if(!is.null(e) && nrow(e@result)>0) res <- e@result
  }
 }
 filt <- res[is.finite(res$pvalue)&res$pvalue<0.05&is.finite(res$Count)&res$Count>=3,,drop=FALSE]
 filt <- filt[order(filt$p.adjust,filt$pvalue),,drop=FALSE]
 name <- paste0(tools::file_path_sans_ext(basename(f)),"_reactome.csv")
 write.csv(res,file.path(args[2],"all",name),row.names=FALSE); write.csv(filt,file.path(args[2],"filtered",name),row.names=FALSE)
}

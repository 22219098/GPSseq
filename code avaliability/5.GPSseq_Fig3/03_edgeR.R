source("common.R"); need(2); mkdir(args[2]); library(edgeR)
groups <- factor(rep(c("saline","MK801"),each=3),levels=c("saline","MK801"))
for(f in files_csv(args[1])) {
 x <- check_animals(read_counts(f)); if(any(grepl("^mt-",rownames(x),ignore.case=TRUE))) stop("Run mt filter first")
 y <- DGEList(counts=x,group=groups)
 y <- y[filterByExpr(y,group=groups,min.count=3),,keep.lib.sizes=FALSE]
 if(!nrow(y) || any(y$samples$lib.size<=0)) stop("No usable expression after filtering: ",f)
 y <- calcNormFactors(y,method="TMM"); design <- model.matrix(~groups)
 y <- estimateDisp(y,design,robust=TRUE)
 res <- topTags(glmLRT(glmFit(y,design),coef=2),n=Inf)$table
 write.csv(data.frame(gene=rownames(res),res),file.path(args[2],paste0(tools::file_path_sans_ext(basename(f)),"_MK801_edgeR_LRT.csv")),row.names=FALSE)
}

source("../5.GPSseq_Fig3/common.R"); need(3); library(enrichplot); library(ggplot2)
r <- readRDS(args[1]); ids <- strsplit(args[2],",",fixed=TRUE)[[1]]
terms <- r@result
eligible <- terms$ID[is.finite(terms$pvalue) & terms$pvalue < .05]
if(!all(ids %in% eligible)) stop("Unknown set or nominal P >= 0.05: ",paste(setdiff(ids,eligible),collapse=", "))
write.csv(r@result[match(ids,r@result$ID),],paste0(args[3],".terms.csv"),row.names=FALSE)
pdf(args[3]); print(gseaplot2(r,geneSetID=ids)); dev.off()

source("../5.GPSseq_Fig3/common.R")
need(2)
library(ggplot2)
d <- read.csv(args[1],check.names=FALSE)
stopifnot(all(c("Description","LogP","Symbols") %in% names(d)),is.numeric(d$LogP),
          all(is.finite(d$LogP)),all(d$LogP<=0))
d$minus_log10P <- -d$LogP
d$GeneCount <- vapply(strsplit(as.character(d$Symbols),",",fixed=TRUE),function(s) {
  x <- trimws(s)
  length(unique(x[!is.na(x) & nzchar(x)]))
},integer(1))
d <- d[d$LogP < -2 & d$GeneCount >= 3,,drop=FALSE]
if(!nrow(d)) stop("No terms pass the GO filters")
if("Gene Ratio" %in% names(d)) {
  d$GeneRatio <- as.numeric(as.character(d[["Gene Ratio"]]))
  if(any(!is.finite(d$GeneRatio) | d$GeneRatio<0 | d$GeneRatio>1))
    stop("Supply Gene Ratio as a fraction from 0 to 1")
  p <- ggplot(d,aes(minus_log10P,Description,size=GeneCount,color=GeneRatio)) + geom_point()
} else {
  p <- ggplot(d,aes(minus_log10P,reorder(Description,minus_log10P))) + geom_col()
}
write.csv(d,paste0(args[2],".csv"),row.names=FALSE)
ggsave(paste0(args[2],".pdf"),p+labs(x="-log10(P)",y=NULL))

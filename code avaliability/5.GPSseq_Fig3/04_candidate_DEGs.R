source("common.R"); need(2); mkdir(args[2])
for(f in files_csv(args[1])) {
 d <- read.csv(f,check.names=FALSE); stopifnot(all(c("gene","logFC","PValue") %in% names(d)))
 d <- d[!is.na(d$logFC)&!is.na(d$PValue)&abs(d$logFC)>0.3&d$PValue<0.05,,drop=FALSE]
 write.csv(d,file.path(args[2],basename(f)),row.names=FALSE)
}

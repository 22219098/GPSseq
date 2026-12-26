source("common.R")
need(2)
d <- do.call(rbind,lapply(files_csv(args[1]),function(f) {
  x <- read.csv(f)
  stopifnot(all(c("PValue","logFC") %in% names(x)))
  keep <- is.finite(x$logFC) & is.finite(x$PValue) & x$PValue < .05
  data.frame(group=sub("_MK801.*$","",basename(f)),
             up=sum(keep & x$logFC > .3), down=sum(keep & x$logFC < -.3))
}))
cfg <- read.csv("config/roi_list.csv")
stopifnot(!anyDuplicated(d$group),setequal(d$group,setdiff(cfg$group,"excluded")))
d$total <- d$up+d$down
write.csv(d,args[2],row.names=FALSE)

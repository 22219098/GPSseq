source("../5.GPSseq_Fig3/common.R")
need(3)
library(rrvgo)
library(org.Mm.eg.db)
df <- read.csv(args[1],check.names=FALSE)
cfg <- read.csv("../5.GPSseq_Fig3/config/roi_list.csv")
regions <- cfg$roi[cfg$group==args[2]]
stopifnot(args[2] %in% c("mPFC","Hippo","Basal_ganglia"), nrow(df)>0,
          all(c("Term","Description","LogP","region") %in% names(df)),
          all(is.finite(df$LogP)),all(df$LogP<=0),all(df$region %in% regions),
          all(grepl("^GO:[0-9]{7}$",df$Term)))
mkdir(args[3])
save_table <- function(x,name) write.csv(x,file.path(args[3],name),row.names=FALSE)
df$NegLogP <- -df$LogP
scores <- tapply(df$NegLogP,df$Term,max)
scores <- setNames(as.numeric(scores),dimnames(scores)[[1]])
sim <- calculateSimMatrix(names(scores),orgdb="org.Mm.eg.db",ont="BP",method="Rel")
if(is.null(sim) || nrow(sim)<3) stop("Too few GO IDs for semantic reduction")
r <- reduceSimMatrix(sim,scores[rownames(sim)],threshold=.75,orgdb="org.Mm.eg.db")
stopifnot(all(c("go","parent","parentTerm","cluster") %in% names(r)),!anyDuplicated(r$go))
r$score <- unname(scores[as.character(r$go)])
stopifnot(all(is.finite(r$score)))
r <- r[ave(r$score,r$cluster,FUN=length)>=3,,drop=FALSE]
if(!nrow(r)) stop("No cluster with at least three terms")
ranked <- aggregate(score~parent,r,sum)
ranked <- ranked[order(-ranked$score,ranked$parent),]
ranked$parentTerm <- r$parentTerm[match(ranked$parent,r$parent)]
top <- head(ranked,15)
sel <- r[r$parent %in% top$parent,c("go","parent")]
joined <- merge(df,sel,by.x="Term",by.y="go")
values <- aggregate(NegLogP~region+parent,joined,max)
grid <- expand.grid(region=regions,parent=top$parent,stringsAsFactors=FALSE)
out <- merge(grid,values,by=c("region","parent"),all.x=TRUE)
out$NegLogP[is.na(out$NegLogP)] <- 0
out$parentTerm <- top$parentTerm[match(out$parent,top$parent)]
out <- out[order(match(out$parent,top$parent),match(out$region,regions)),]
save_table(r,"reducedTerms.csv")
save_table(ranked,"parent_scores.csv")
save_table(joined,"filtered_go.csv")
save_table(out,"heatmap.csv")

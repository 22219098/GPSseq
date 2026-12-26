args <- commandArgs(TRUE)
stopifnot(length(args)==2)
x <- as.matrix(read.csv(args[1],row.names=1,check.names=FALSE))
stopifnot(ncol(x)==48,nrow(x)>0,all(is.finite(x)),!anyDuplicated(colnames(x)))
df <- data.frame(region=colnames(x),RMS_t=sqrt(colMeans(x^2)),mean_abs_t=colMeans(abs(x)))
df <- df[order(-df$RMS_t,df$region),]
dir.create(args[2],recursive=TRUE,showWarnings=FALSE)
write.csv(df,file.path(args[2],"RMSt.csv"),row.names=FALSE)
write.csv(head(df,5),file.path(args[2],"top5.csv"),row.names=FALSE)

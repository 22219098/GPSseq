source("../5.GPSseq_Fig3/common.R"); need(2); library(ggplot2)
d <- read.csv(args[1],check.names=FALSE); names(d)[1] <- "gene"
d$DEG <- ifelse(d$PValue<.05 & d$logFC>.3,"Up",ifelse(d$PValue<.05 & d$logFC< -.3,"Down","Other"))
d$minus_log10P <- -log10(d$PValue)
write.csv(d,paste0(args[2],".csv"),row.names=FALSE)
ggsave(paste0(args[2],".pdf"),ggplot(d,aes(logFC,minus_log10P,color=DEG))+geom_point()+geom_vline(xintercept=c(-.3,.3),linetype=2)+geom_hline(yintercept=-log10(.05),linetype=2))

library(rrvgo)
library(org.Mm.eg.db)
args <- commandArgs(TRUE)
stopifnot(length(args) == 2)
out <- args[2]
regions <- read.csv(file.path(out, "top5.csv"))$region
go <- read.csv(args[1], check.names = FALSE)
go$regulation <- sub("regulated$", "", tolower(trimws(go$regulation)))
go <- subset(go, brain_region %in% regions & grepl("^GO:[0-9]+$", Term))
stopifnot(all(go$regulation %in% c("up","down")), all(is.finite(go$LogP)), all(go$LogP <= 0))
go <- go[order(go$LogP, go$Term), ]
go <- go[!duplicated(go[c("brain_region","regulation","Term")]), ]
key <- interaction(go$brain_region, go$regulation, drop = TRUE)
go <- go[ave(seq_len(nrow(go)), key, FUN = seq_along) <= 20, ]
write.csv(go, file.path(out, "terms.csv"), row.names = FALSE)
scores <- tapply(-go$LogP, go$Term, max)
scores <- setNames(as.numeric(scores), names(scores))
sim <- calculateSimMatrix(names(scores), orgdb = "org.Mm.eg.db", ont = "BP", method = "Rel")
reduced <- reduceSimMatrix(sim, scores = scores[rownames(sim)], threshold = 0.75, orgdb = "org.Mm.eg.db")
write.csv(reduced, file.path(out, "reduced.csv"), row.names = FALSE)

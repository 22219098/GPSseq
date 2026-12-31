library(rrvgo)
library(org.Mm.eg.db)
args <- commandArgs(TRUE)
stopifnot(length(args) == 2)
out <- args[2]
regions <- read.csv(file.path(out, "top5.csv"), stringsAsFactors = FALSE)$region
go <- read.csv(args[1], check.names = FALSE, stringsAsFactors = FALSE)
stopifnot(all(c("brain_region", "regulation", "Term", "LogP", "InTerm_InList") %in% names(go)))
go$brain_region <- trimws(go$brain_region)
go$Term <- trimws(go$Term)
go$regulation <- sub("regulated$", "", tolower(trimws(go$regulation)))
go$regulation[go$regulation == "positive"] <- "up"
go$regulation[go$regulation == "negative"] <- "down"
go <- subset(go, brain_region %in% regions & grepl("^GO:[0-9]+$", Term))

# Without cluster ranks, the input contains the members of the selected summary clusters.
rank_col <- intersect(c("summary_rank", "cluster_rank", "GroupID"), names(go))
if (length(rank_col)) {
  id <- trimws(as.character(go[[rank_col[1]]]))
  cluster <- as.numeric(sub("_.*$", "", id))
  stopifnot(all(is.finite(cluster)), all(cluster == floor(cluster)))
  go <- go[cluster >= 1 & cluster <= 20, , drop = FALSE]
}
stopifnot(nrow(go) > 0, all(go$regulation %in% c("up", "down")),
          all(is.finite(go$LogP)), all(go$LogP <= 0))
go <- go[order(go$LogP, go$Term), ]
go <- go[!duplicated(go[c("brain_region", "regulation", "Term")]), ]
write.csv(go, file.path(out, "terms.csv"), row.names = FALSE)
scores <- tapply(-go$LogP, go$Term, max)
scores <- setNames(as.numeric(scores), names(scores))
sim <- calculateSimMatrix(names(scores), orgdb = "org.Mm.eg.db", ont = "BP", method = "Rel")
reduced <- reduceSimMatrix(sim, scores = scores[rownames(sim)], threshold = 0.75, orgdb = "org.Mm.eg.db")
write.csv(reduced, file.path(out, "reduced.csv"), row.names = FALSE)

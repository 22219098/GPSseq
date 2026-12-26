library(igraph)
args <- commandArgs(TRUE)
stopifnot(length(args) == 3)
x <- as.matrix(read.csv(args[1], row.names = 1, check.names = FALSE))
ann <- read.csv(args[2])
out <- args[3]
dir.create(out, recursive = TRUE, showWarnings = FALSE)
stopifnot(ncol(x) == 48, !anyDuplicated(ann$region), setequal(colnames(x), ann$region))
ann <- ann[match(colnames(x), ann$region), ]
rho <- cor(x, method = "spearman")
write.csv(rho, file.path(out, "spearman.csv"))
percentile <- function(x) (rank(x, ties.method = "min") - 1) / (length(x) - 1)

for (label in c("Positive", "Negative")) {
  save_table <- function(x, file) write.csv(x, file.path(out, paste0(label, "_", file, ".csv")),
                                              row.names = FALSE)
  idx <- which(upper.tri(rho) & (if (label == "Positive") rho > 0 else rho < 0), arr.ind = TRUE)
  edges <- data.frame(from = rownames(rho)[idx[, 1]], to = colnames(rho)[idx[, 2]],
                      signed_cor = rho[idx], weight = abs(rho[idx]))
  edges <- edges[order(-edges$weight), ]
  previous <- NULL
  summary_rows <- list()
  for (step in 2:16) {
    fraction <- step / 40
    retained <- head(edges, ceiling(nrow(edges) * step / 40))
    g <- graph_from_data_frame(retained, directed = FALSE, vertices = data.frame(name = ann$region))
    nodes <- ann
    nodes$degree <- degree(g)
    nodes$strength <- strength(g, weights = E(g)$weight)
    nodes$eigenvector <- eigen_centrality(g, directed = FALSE, weights = E(g)$weight)$vector
    nodes$NodeScore <- (percentile(nodes$strength) + percentile(nodes$eigenvector)) / 2
    nodes$high_priority <- nodes$NodeScore >= quantile(nodes$NodeScore, 0.80)
    stability <- function(key) {
      if (is.null(previous)) return(NA_real_)
      cor(previous[[key]], nodes[[key]], method = "spearman")
    }
    summary_rows[[step - 1]] <- data.frame(fraction = fraction, density = edge_density(g),
      isolated = mean(nodes$degree == 0), largest_component = max(components(g)$csize) / vcount(g),
      degree_rho = stability("degree"), strength_rho = stability("strength"),
      eigenvector_rho = stability("eigenvector"))
    previous <- nodes
    if (step %in% c(11, 16)) {
      save_table(retained, paste0("edges_", 100 * fraction))
      save_table(nodes, paste0("nodes_", 100 * fraction))
    }
    if (step == 11) {
      groups <- aggregate(NodeScore ~ system, nodes, mean)
      names(groups)[2] <- "GroupScore"
      groups$n_ROIs <- as.integer(table(nodes$system)[groups$system])
      save_table(groups[order(-groups$GroupScore), ], "groups")
    }
  }
  save_table(do.call(rbind, summary_rows), "topology")
}

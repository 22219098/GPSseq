args <- commandArgs(TRUE)
stopifnot(length(args) == 1)
out <- args[1]
primary_pct <- 25
percentile <- function(x) {
  if (length(unique(x)) < 2) return(numeric(length(x)))
  (rank(x, ties.method = "average") - 1) / (length(x) - 1)
}

rank_pairs <- function(edges, nodes) {
  eigen <- percentile(nodes$eigenvector)
  edges$edge_percentile <- percentile(edges$weight)
  edges$node_pair_score <- vapply(seq_len(nrow(edges)), function(i) {
    endpoints <- match(c(edges$from[i], edges$to[i]), nodes$region)
    s <- nodes$strength
    s[endpoints] <- pmax(0, s[endpoints] - edges$weight[i])
    mean((percentile(s)[endpoints] + eigen[endpoints]) / 2)
  }, numeric(1))
  edges$pair_score <- (edges$edge_percentile + edges$node_pair_score) / 2
  ids <- paste(pmin(edges$from, edges$to), pmax(edges$from, edges$to), sep = " -- ")
  edges[order(-edges$pair_score, -edges$edge_percentile, -edges$node_pair_score, ids), ]
}

compare_groups <- function(e, groups) {
  w <- e$weight
  a <- match(e$from, names(groups))
  b <- match(e$to, names(groups))
  within <- sum(choose(table(groups), 2))
  possible <- c(within, choose(length(groups), 2) - within)
  same <- groups[a] == groups[b]
  stats <- do.call(rbind, lapply(1:2, function(i) {
    x <- w[if (i == 1) same else !same]
    data.frame(type = c("Within", "Between")[i], n = length(x), proportion = length(x)/length(w),
               mean_weight = mean(x), median_weight = median(x), total_weight = sum(x),
               density = length(x)/possible[i])
  }))
  difference <- function(labels) {
    k <- labels[a] == labels[b]
    c(weight = mean(w[k]) - mean(w[!k]), density = sum(k)/possible[1] - sum(!k)/possible[2])
  }
  observed <- difference(groups)
  set.seed(123)
  null <- replicate(10000, difference(sample(groups)))
  tests <- do.call(rbind, lapply(names(observed), function(key) {
    v <- null[key, ]
    v <- v[is.finite(v)]
    x <- observed[[key]]
    p <- function(hit) (sum(hit) + 1)/(length(v) + 1)
    data.frame(metric = key, difference = x, z = (x - mean(v))/sd(v),
               greater = p(v >= x), less = p(v <= x), two_sided = p(abs(v) >= abs(x)))
  }))
  list(summary = stats, tests = tests)
}

enrich_pairs <- function(e, groups) {
  a <- unname(groups[e$from])
  b <- unname(groups[e$to])
  n <- nrow(e)
  k <- ceiling(n * primary_pct / 100)
  z <- aggregate(cbind(N = rep(1, n), observed = as.integer(seq_len(n) <= k)),
                 list(group1 = pmin(a,b), group2 = pmax(a,b)), sum)
  z$expected <- z$N * k / n
  z$log2_enrichment <- log2((z$observed + 0.5)/(z$expected + 0.5))
  z$P <- phyper(z$observed - 1, z$N, n - z$N, k, lower.tail = FALSE)
  z$FDR <- p.adjust(z$P, "BH")
  z
}

endpoints <- function(pairs, groups) {
  background <- table(groups)
  do.call(rbind, lapply(seq(10, 30, 5), function(pct) {
    top <- head(pairs, ceiling(nrow(pairs) * pct / 100))
    ids <- c(top$from, top$to)
    counts <- table(factor(groups[ids[ids != "RSD"]], levels = names(background)))
    observed <- as.numeric(counts)/sum(counts)
    expected <- as.numeric(background)/sum(background)
    data.frame(fraction = pct/100, system = names(background), count = as.numeric(counts),
               observed = observed, expected = expected, enrichment = observed/expected)
  }))
}

for (label in c("Positive", "Negative")) {
  path <- function(name) file.path(out, paste0(label, "_", name, ".csv"))
  edges <- read.csv(path("edges_30"))
  nodes <- read.csv(path("nodes_30"))
  pairs <- rank_pairs(edges, nodes)
  write.csv(pairs, path("pairs"), row.names = FALSE)
  groups <- setNames(nodes$system, nodes$region)
  groups <- groups[names(groups) != "RSD"]
  eligible <- subset(pairs, from != "RSD" & to != "RSD")
  comparison <- compare_groups(eligible, groups)
  write.csv(comparison$summary, path("within_between"), row.names = FALSE)
  write.csv(comparison$tests, path("permutation"), row.names = FALSE)
  write.csv(enrich_pairs(eligible, groups), path("group_pairs"), row.names = FALSE)
  summary_table <- endpoints(pairs, groups)
  write.csv(summary_table, path("endpoints"), row.names = FALSE)
  write.csv(subset(summary_table, fraction == primary_pct / 100),
            path(paste0("endpoints_", primary_pct)), row.names = FALSE)
}

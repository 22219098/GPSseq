args <- commandArgs(TRUE)
stopifnot(length(args) == 3)
read_terms <- function(file, direction) {
  x <- read.csv(file, check.names = FALSE)
  if ("GroupID" %in% names(x)) x <- x[grepl("_Summary$", x$GroupID), ]
  ratio <- vapply(strsplit(as.character(x$InTerm_InList), "/", fixed = TRUE), function(v) {
    if (length(v) == 2) as.numeric(v[1])/as.numeric(v[2]) else as.numeric(v[1])
  }, numeric(1))
  stopifnot(all(is.finite(ratio)), all(ratio > 0 & ratio <= 1))
  data.frame(Direction = direction, Description = x$Description,
             GeneRatio = ratio, NegLogP = -as.numeric(x$LogP))
}
terms <- rbind(read_terms(args[1], "up"), read_terms(args[2], "down"))
write.csv(terms, args[3], row.names = FALSE)

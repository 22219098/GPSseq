args <- commandArgs(TRUE)
stopifnot(length(args) == 1)
for (kind in c("FitD", "FitU")) {
  inp <- file.path(args[1], paste0(kind, "_by_region"))
  out <- file.path(args[1], paste0(kind, "_candidates"))
  dir.create(out, recursive = TRUE, showWarnings = FALSE)
  files <- list.files(inp, pattern = "[.]csv$", full.names = TRUE)
  stopifnot(length(files) == 48)
  for (f in files) {
    x <- read.csv(f, check.names = FALSE)
    keep <- is.finite(x$P.Value) & is.finite(x$logFC) & x$P.Value < 0.05 & abs(x$logFC) > 0.3
    write.csv(x[keep, ], file.path(out, basename(f)), row.names = FALSE)
  }
}

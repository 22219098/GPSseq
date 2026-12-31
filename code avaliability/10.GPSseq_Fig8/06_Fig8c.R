input_file <- "Fig8c_20.csv"
short_names <- FALSE
panel_tag <- "c"
title_text <- "Prioritization of 20 representative candidates"

library(grid)
args <- commandArgs(trailingOnly = TRUE)
if (!interactive() && length(args)) input_file <- args[1]
if (!file.exists(input_file)) {
  script <- grep("^--file=", commandArgs(FALSE), value = TRUE)
  if (length(script)) {
    nearby <- file.path(dirname(sub("^--file=", "", script[1])), input_file)
    if (file.exists(nearby)) input_file <- nearby
  }
}
if (!file.exists(input_file) && interactive()) input_file <- file.choose()
if (!file.exists(input_file)) stop("Cannot locate Fig8c_20.csv")
out <- dirname(normalizePath(input_file))
d <- read.csv(input_file, check.names = FALSE, stringsAsFactors = FALSE,
              fileEncoding = "UTF-8-BOM", na.strings = c("", "NA", "N/A"))
names(d)[1] <- sub("^\ufeff", "", names(d)[1])
groups <- c("Both", "FitD+ only", "FitU only")
cols <- c("Predicted BBB permeability", "Behavioral interpretability",
          "Pharmacological specificity", "Plausibility of therapeutic direction",
          "Disease-related pathway relevance", "Feasibility of repeated administration",
          "Cardiovascular safety", "Severe neurotoxicity safety", "Systemic safety")
row_text <- c("BBB\npermeability", "Behavioral\ninterpretability", "Specificity",
              "Therapeutic\ndirection", "Disease\nrelevance", "Repeat\nfeasibility",
              "Cardiovascular", "Neurotoxicity", "Systemic\nsafety")
stopifnot(all(c("Compound","Label","Source",cols) %in% names(d)),
          nrow(d) == 20, !anyDuplicated(d$Compound), setequal(d$Source, groups))
d <- d[order(match(d$Source, groups), seq_len(nrow(d))), , drop = FALSE]
v <- as.matrix(d[, cols, drop = FALSE])
stopifnot(is.numeric(v), all(is.finite(v)), all(v[, 1] >= 0 & v[, 1] <= 1),
          all(v[, -1] %in% c(0, 0.5, 1)))
drugs <- toupper(if (short_names) d$Label else d$Compound)

W <- 560
H <- if (short_names) 395 else 475
dx <- 20
dy <- 23
x <- 58 + dx * (seq_len(nrow(d)) - 1) + 5 * (match(d$Source, groups) - 1)
y <- 55 + dy * (0:8) + 9 * c(0,1,2,2,2,3,3,3,3)
blocks <- list(1, 2, 3:5, 6:9)
left_text <- c("BBB", "Behavior", "Mechanistic\nvalidity", "Safety block")
red <- c("#FFFFFF", "#EAB6C2", "#B31B39")
amber <- colorRamp(c("#F7EFE1", "#EEC56E", "#C7671F"))
bbb_rgb <- round(amber(v[, 1]))
bbb_fill <- rgb(bbb_rgb[,1], bbb_rgb[,2], bbb_rgb[,3], maxColorValue = 255)

draw_fig <- function() {
  grid.newpage()
  scale <- min(dev.size("in") * 72 / c(W, H))
  pushViewport(viewport(width = unit(W * scale, "bigpts"), height = unit(H * scale, "bigpts"),
                        xscale = c(0, W), yscale = c(0, H)))
  label <- function(txt, xx, yy, size, rot = 0, just = "centre", bold = FALSE) {
    grid.text(txt, x = xx, y = H - yy, default.units = "native",
              rot = rot, just = c(just, "centre"),
              gp = gpar(fontfamily = "sans", fontsize = size * scale,
                        fontface = if (bold) "bold" else "plain",
                        lineheight = 1.03, col = "#101010"))
  }
  label(panel_tag, 10, 12, 15, bold = TRUE)
  label(title_text, (min(x) + max(x) + dx)/2, 19, 14, bold = TRUE)
  for (g in groups) {
    xx <- x[d$Source == g]
    label(g, (min(xx) + max(xx) + dx)/2, 43, 10, bold = TRUE)
  }
  for (i in seq_along(y)) {
    fills <- if (i == 1) bbb_fill else red[match(v[,i], c(0, 0.5, 1))]
    grid.rect(x = x + dx/2, y = H - y[i] - dy/2,
              width = unit(dx, "native"), height = unit(dy, "native"),
              default.units = "native", gp = gpar(fill = fills, col = NA))
    label(row_text[i], max(x) + dx + 4, y[i] + dy/2, 9.6, just = "left")
  }
  rule <- gpar(col = "#161616", lwd = scale, lineend = "butt", linejoin = "mitre")
  for (b in seq_along(blocks)) {
    yy <- y[blocks[[b]]]
    top <- min(yy)
    bottom <- max(yy) + dy
    label(left_text[b], if (b == 3) 43 else 49, (top + bottom)/2, 9,
          rot = 90, bold = TRUE)
    for (g in groups) {
      xx <- x[d$Source == g]
      xb <- c(xx, max(xx) + dx)
      yb <- c(yy, bottom)
      grid.segments(xb, H - top, xb, H - bottom, default.units = "native", gp = rule)
      grid.segments(min(xb), H - yb, max(xb), H - yb, default.units = "native", gp = rule)
    }
  }
  for (j in seq_along(x)) {
    label(sprintf("%.2f", v[j,1]), x[j] + dx/2, y[1] + dy/2, 7.4)
    label(drugs[j], x[j] + dx/2, max(y) + dy + 4, 9.2, rot = 90, just = "right")
  }
  popViewport()
}
pdf(file.path(out, "Fig8c.pdf"), width = W/72, height = H/72, bg = "white",
    family = "Helvetica", useDingbats = FALSE)
tryCatch(draw_fig(), finally = dev.off())
png(file.path(out, "Fig8c.png"), width = W/72, height = H/72, units = "in",
    res = 600, bg = "white")
tryCatch(draw_fig(), finally = dev.off())
if (interactive()) draw_fig()

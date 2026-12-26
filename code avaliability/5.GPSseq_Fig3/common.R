args <- commandArgs(trailingOnly=TRUE)
need <- function(n) if(length(args)!=n) stop("Expected ", n, " arguments, received ", length(args))
mkdir <- function(p) dir.create(p, recursive=TRUE, showWarnings=FALSE)
read_counts <- function(p) {
 x <- as.matrix(read.csv(p,row.names=1,check.names=FALSE))
 if(!nrow(x)||any(!nzchar(trimws(rownames(x))))||!is.numeric(x)||any(!is.finite(x))||any(x<0)||any(x!=floor(x))||anyDuplicated(colnames(x))) stop("Invalid counts: ",p)
 x
}
animals <- c("sa1","sa2","sa3","MK1","MK2","MK3")
check_animals <- function(x) {
 if(!setequal(colnames(x),animals)) stop("Unexpected animal IDs in count matrix")
 x[,animals,drop=FALSE]
}
files_csv <- function(p) { f <- sort(list.files(p,pattern="\\.csv$",full.names=TRUE)); if(!length(f)) stop("No CSV files: ",p); f }

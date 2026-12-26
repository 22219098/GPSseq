read_counts <- function(path) {
 d <- read.csv(path, check.names=FALSE, colClasses='character')
 genes <- d[[1]]
 if(anyNA(genes) || any(!nzchar(genes)) || anyDuplicated(names(d)[-1])) stop('Invalid identifiers')
 m <- as.matrix(d[-1]); storage.mode(m) <- 'numeric'
 if(any(!is.finite(m)) || any(m<0) || any(m != floor(m))) stop('Expected nonnegative integer raw counts')
 rowsum(m, genes, reorder=FALSE)
}
filter_counts <- function(m) {
 if(any(colSums(m)==0)) stop('Zero library')
 m <- m[rowSums(m)>0 & !grepl('^mt-|^Mt-|^MT-|^Rpl|^Rps|^Hba|^Hbb',rownames(m)),,drop=FALSE]
 m <- m[rowSums(edgeR::cpm(m)>1)>=ceiling(ncol(m)*0.2),,drop=FALSE]
 if(!nrow(m) || any(colSums(m)==0)) stop('Empty filtered matrix')
 m
}
logcpm <- function(m) edgeR::cpm(filter_counts(m),log=TRUE,prior.count=1)
metadata <- function(path,m) {
 d <- read.csv(path, colClasses='character')
 stopifnot(all(c('sample','animal','ROI') %in% names(d)), !anyDuplicated(d$sample),setequal(d$sample,colnames(m)))
 d <- d[match(colnames(m),d$sample),,drop=FALSE]
 required <- d[,c('sample','animal','ROI')]
 if(anyNA(required) || any(required == '')) stop('Missing metadata')
 d
}

check_pilot <- function(d) {
  stopifnot(length(unique(d$animal))==3, length(unique(d$ROI))==12,
            all(table(d$animal,d$ROI)==1))
}

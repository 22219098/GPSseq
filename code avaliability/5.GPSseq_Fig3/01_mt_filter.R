source("common.R"); need(2); mkdir(args[2])
files <- files_csv(args[1])
rois <- read.csv("config/roi_list.csv")$roi
if(!setequal(basename(files),paste0(rois,".csv"))) stop("Expected the 50 post-QC ROI files")
for(f in files) {
 x <- check_animals(read_counts(f)); x <- x[!grepl("^mt-",rownames(x),ignore.case=TRUE),,drop=FALSE]
 write.csv(x,file.path(args[2],basename(f)))
}

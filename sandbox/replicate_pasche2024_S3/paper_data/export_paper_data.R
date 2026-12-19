# Export the data set of Pasche & Engelke (2024, Suppl. S.3, Model 1) to CSV.
# Data_backup.rds comes from the authors' repository github.com/opasche/EQRN_Results
# (data/simulations/iid_data_interm/binorm_sigmoid/Data_backup.rds; generated with seed 0).
# It is a list with dat (X, Y: training, n = 5000), dat_valid (X, Y: validation, n = 2000)
# and X_test (5000 test points). Run from the project folder:
#   Rscript sandbox/replicate_pasche2024_S3/paper_data/export_paper_data.R
here <- "sandbox/replicate_pasche2024_S3/paper_data"
d <- readRDS(file.path(here, "Data_backup.rds"))
write.csv(data.frame(y = d$dat$Y, d$dat$X), file.path(here, "train.csv"), row.names = FALSE)
write.csv(data.frame(y = d$dat_valid$Y, d$dat_valid$X), file.path(here, "valid.csv"), row.names = FALSE)
write.csv(data.frame(d$X_test), file.path(here, "test.csv"), row.names = FALSE)
cat("train", dim(d$dat$X), " valid", dim(d$dat_valid$X), " test", dim(d$X_test), "\n")

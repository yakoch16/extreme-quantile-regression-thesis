# Install the R packages for the method comparison (run once).
#
#   conda activate evt-thesis
#   Rscript r/install_packages.R
#
# Prerequisites on macOS: Xcode command line tools (xcode-select --install),
# needed to compile erf and evgam.

options(repos = c(CRAN = "https://cloud.r-project.org"))

cran <- c("grf", "jsonlite", "remotes", "evgam", "EQRN", "treeClust", "POT", "ismev",
          "ggplot2", "purrr", "Rdpack", "tibble", "rngtools", "dplyr", "foreach", "tidyr")
missing <- setdiff(cran, rownames(installed.packages()))
if (length(missing)) install.packages(missing)

# erf requests C++11 in its Makevars, but current RcppArmadillo needs C++14.
# Temporarily raise the standard for this one build.
makevars <- file.path(Sys.getenv("HOME"), ".R", "Makevars")
had_makevars <- file.exists(makevars)
if (!had_makevars) {
  dir.create(dirname(makevars), showWarnings = FALSE)
  writeLines("CXX11STD = -std=gnu++14", makevars)
}
remotes::install_github("nicolagnecco/erf", upgrade = "never")
if (!had_makevars) file.remove(makevars)

remotes::install_github("JVelthoen/gbex", upgrade = "never")

# EQRN runs on torch; this downloads libtorch (~200 MB) the first time.
if (!EQRN::backend_is_installed()) EQRN::install_backend()

for (p in c("erf", "gbex", "evgam", "EQRN", "grf")) {
  cat(sprintf("%-6s %s\n", p, as.character(packageVersion(p))))
}
cat("EQRN backend installed:", EQRN::backend_is_installed(), "\n")

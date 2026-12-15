#!/usr/bin/env Rscript
# Generate reference fixtures from the R package `stylo` for pystylo's parity
# tests. Run once (requires: install.packages("stylo")):
#
#   Rscript generate_fixtures.R
#
# Outputs CSV files into ./fixtures, which are committed so the Python tests
# can run without R.

suppressMessages(library(stylo))

# Locate this script's directory so paths work regardless of the working dir.
args <- commandArgs(trailingOnly = FALSE)
file_arg <- grep("--file=", args, value = TRUE)
here <- if (length(file_arg)) dirname(sub("--file=", "", file_arg)) else getwd()

corpus_dir <- file.path(here, "corpus")
out_dir <- file.path(here, "fixtures")
dir.create(out_dir, showWarnings = FALSE)

MFW <- 20  # sample corpus is small; keep at or below the shared vocabulary size

parsed <- load.corpus.and.parse(
  files        = "all",
  corpus.dir   = corpus_dir,
  corpus.lang  = "English",
  features     = "w",
  ngram.size   = 1,
  preserve.case = FALSE
)

freq_list <- make.frequency.list(parsed, head = MFW)
freqs <- make.table.of.frequencies(parsed, features = freq_list, relative = TRUE)

write.csv(freqs, file = file.path(out_dir, sprintf("freq_table_mfw%d.csv", MFW)))

# stylo's dedicated distance functions. Each takes the frequency table and
# applies its own scaling internally (z-scoring for the Delta measures).
# Note: dist.simple is Eder's Simple Delta.
stylo_measures <- c(
  "dist.delta", "dist.argamon", "dist.eder", "dist.simple",
  "dist.wurzburg", "dist.cosine", "dist.minmax"
)
for (m in stylo_measures) {
  res <- tryCatch({
    fn <- getFromNamespace(m, "stylo")
    d <- as.matrix(fn(freqs))
    write.csv(d, file = file.path(out_dir, sprintf("%s_mfw%d.csv", m, MFW)))
    "ok"
  }, error = function(e) paste("SKIPPED:", conditionMessage(e)))
  cat(sprintf("%-20s %s\n", m, res))
}

# Euclidean / Manhattan / Canberra are not dedicated stylo functions; stylo
# applies base-R dist() to the relative-frequency table for these.
base_measures <- c("euclidean", "manhattan", "canberra")
for (bm in base_measures) {
  res <- tryCatch({
    d <- as.matrix(dist(freqs, method = bm))
    write.csv(d, file = file.path(out_dir, sprintf("dist.%s_mfw%d.csv", bm, MFW)))
    "ok"
  }, error = function(e) paste("SKIPPED:", conditionMessage(e)))
  cat(sprintf("%-20s %s\n", paste0("dist.", bm), res))
}

writeLines(as.character(MFW), file.path(out_dir, "MFW.txt"))
cat("Fixtures written to", out_dir, "\n")

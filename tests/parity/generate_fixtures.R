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
  "dist.wurzburg", "dist.cosine", "dist.minmax", "dist.entropy"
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

# ---------------------------------------------------------------------------
# Supervised classification: classify() with the Delta method.
# Train on each author's text1, test on each author's text2.
# ---------------------------------------------------------------------------
cls_root <- file.path(here, "_cls_tmp")
prim <- file.path(cls_root, "primary_set")
sec <- file.path(cls_root, "secondary_set")
unlink(cls_root, recursive = TRUE)
dir.create(prim, recursive = TRUE, showWarnings = FALSE)
dir.create(sec, recursive = TRUE, showWarnings = FALSE)
file.copy(file.path(corpus_dir, "authorA_text1.txt"), file.path(prim, "authorA_text1.txt"))
file.copy(file.path(corpus_dir, "authorB_text1.txt"), file.path(prim, "authorB_text1.txt"))
file.copy(file.path(corpus_dir, "authorA_text2.txt"), file.path(sec, "authorA_text2.txt"))
file.copy(file.path(corpus_dir, "authorB_text2.txt"), file.path(sec, "authorB_text2.txt"))

old_wd <- getwd()
setwd(cls_root)
res <- classify(
  gui = FALSE,
  training.corpus.dir = "primary_set",
  test.corpus.dir = "secondary_set",
  mfw.min = MFW, mfw.max = MFW,
  distance.measure = "delta", classification.method = "delta",
  corpus.lang = "English", analyzed.features = "w",
  ngram.size = 1, preserve.case = FALSE
)
setwd(old_wd)

# Distance table is test (rows) x training (cols); compared positionally.
dt <- as.matrix(res$distance.table)
write.csv(dt, file.path(out_dir, sprintf("classify_delta_disttable_mfw%d.csv", MFW)))
pred <- data.frame(
  sample = rownames(dt),
  predicted = as.character(res$predicted),
  expected = as.character(res$expected),
  stringsAsFactors = FALSE
)
write.csv(pred, file.path(out_dir, "classify_delta_predicted.csv"), row.names = FALSE)
unlink(cls_root, recursive = TRUE)
cat("classify (delta)      ok\n")

# ---------------------------------------------------------------------------
# Contrastive analysis: the Zeta family on a fixed comparison table, and
# delete.stop.words on the parity corpus.
# ---------------------------------------------------------------------------
zeta_words <- c("alpha", "beta", "gamma", "delta", "eps", "zeta_w", "eta", "theta")
zeta_primary   <- c(90, 10, 55, 30,  5, 70,  0, 44)
zeta_secondary <- c(20, 65, 50, 35, 40, 68, 12,  0)
zeta_comp <- cbind(comparison.primary = zeta_primary, comparison.secondary = zeta_secondary)
rownames(zeta_comp) <- zeta_words
write.csv(zeta_comp, file.path(out_dir, "zeta_comparison_input.csv"))

dump_zeta_pair <- function(res, stem) {
  write.csv(data.frame(feature = names(res$words_preferred),
                       score = as.numeric(res$words_preferred)),
            file.path(out_dir, paste0(stem, "_preferred.csv")), row.names = FALSE)
  write.csv(data.frame(feature = names(res$words_avoided),
                       score = as.numeric(res$words_avoided)),
            file.path(out_dir, paste0(stem, "_avoided.csv")), row.names = FALSE)
}
dump_zeta_pair(zeta.craig(zeta_comp, 0.1), "zeta_craig")
dump_zeta_pair(zeta.eder(zeta_comp, 0.1), "zeta_eder")
suppressWarnings(dump_zeta_pair(zeta.chisquare(zeta_comp), "zeta_chisquare"))

pron <- stylo.pronouns(corpus.lang = "English")
after_del <- delete.stop.words(parsed, stop.words = pron)
write.csv(
  data.frame(doc = names(parsed),
             n_before = sapply(parsed, length),
             n_after = sapply(after_del, length),
             row.names = NULL),
  file.path(out_dir, "delete_stopwords_counts.csv"), row.names = FALSE
)
cat("zeta + delete.stop.words ok\n")

# ---------------------------------------------------------------------------
# English.all parity: a tiny corpus rich in hyphenated compounds and clitic
# contractions, tokenised with stylo's DEFAULT (corpus.lang = "English.all",
# which keeps "self-evident" whole and rewrites "don't" -> "don^t"). This locks
# pystylo's default tokeniser against stylo at the unit level.
# ---------------------------------------------------------------------------
MFW_EA <- 12
parsed_ea <- load.corpus.and.parse(
  files = "all", corpus.dir = file.path(here, "corpus_ea"),
  corpus.lang = "English.all", features = "w", ngram.size = 1,
  preserve.case = FALSE
)
freq_list_ea <- make.frequency.list(parsed_ea, head = MFW_EA)
freqs_ea <- make.table.of.frequencies(parsed_ea, features = freq_list_ea, relative = TRUE)
write.csv(freqs_ea, file.path(out_dir, sprintf("ea_freq_table_mfw%d.csv", MFW_EA)))
for (m in c("dist.delta", "dist.wurzburg")) {
  d <- as.matrix(getFromNamespace(m, "stylo")(freqs_ea))
  write.csv(d, file.path(out_dir, sprintf("ea_%s_mfw%d.csv", sub("dist\\.", "", m), MFW_EA)))
}
writeLines(as.character(MFW_EA), file.path(out_dir, "MFW_EA.txt"))
cat("English.all fixtures ok (top features:",
    paste(head(freq_list_ea, 8), collapse = ", "), ")\n")

# ---------------------------------------------------------------------------
# performance.measures: per-class precision/recall/F + macro averages on a
# fixed predicted/expected vector (multi-class, with one never-predicted class).
# ---------------------------------------------------------------------------
pm_expected  <- c("A", "A", "A", "A", "B", "B", "B", "C", "C", "C")
pm_predicted <- c("A", "A", "A", "B", "B", "B", "C", "C", "A", "C")
pm <- performance.measures(pm_predicted, pm_expected)
write.csv(
  data.frame(class = names(pm$precision),
             precision = as.numeric(pm$precision),
             recall = as.numeric(pm$recall),
             f = as.numeric(pm$f)),
  file.path(out_dir, "performance_per_class.csv"), row.names = FALSE)
write.csv(
  data.frame(metric = c("accuracy", "avg.precision", "avg.recall", "avg.f"),
             value = c(pm$accuracy, pm$avg.precision, pm$avg.recall, pm$avg.f)),
  file.path(out_dir, "performance_summary.csv"), row.names = FALSE)
cat("performance.measures  ok\n")

writeLines(as.character(MFW), file.path(out_dir, "MFW.txt"))
cat("Fixtures written to", out_dir, "\n")

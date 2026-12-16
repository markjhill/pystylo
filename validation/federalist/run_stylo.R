#!/usr/bin/env Rscript
# Classify the 12 disputed Federalist papers against the sole-author training set
# (Hamilton / Madison / Jay) with R stylo. Expected answer: Madison for all 12.
suppressMessages(library(stylo))

root <- "C:/Users/markj/coding/github/pystylo/validation/federalist"
setwd(file.path(root, "corpus"))

methods <- c("delta", "svm", "nsc")
test_files <- sort(sub("\\.txt$", "", list.files("test")))

rows <- list()
for (meth in methods) {
  res <- classify(
    gui = FALSE,
    training.corpus.dir = "train", test.corpus.dir = "test",
    mfw.min = 300, mfw.max = 300, culling.min = 0, culling.max = 0,
    analyzed.features = "w", ngram.size = 1, preserve.case = FALSE,
    classification.method = meth, distance.measure = "delta"
  )
  samp <- names(res$predicted)
  if (is.null(samp) || length(samp) != length(res$predicted)) samp <- test_files
  rows[[meth]] <- data.frame(
    sample = samp, method = meth,
    predicted = as.character(res$predicted), stringsAsFactors = FALSE
  )
}
# stylo's classify() dumps working files into the corpus dir; remove them.
file.remove(Filter(file.exists, c(
  "classify_config.txt", "final_results.txt",
  "freq_table_primary_set.txt", "freq_table_secondary_set.txt", "wordlist.txt"
)))

out <- do.call(rbind, rows)
write.csv(out, file.path(root, "stylo_predictions.csv"), row.names = FALSE)
cat("\n--- R stylo predictions ---\n")
print(out)
cat("\nMadison share per method:\n")
print(tapply(out$predicted == "Madison", out$method, mean))

#!/usr/bin/env Rscript
# Reproduce stylo's own `novels` example (9 novels: Austen x3, the three Brontes x6).
# Exports the texts, then writes the Delta and Wurzburg (Cosine Delta) distance
# matrices at 100 MFW and a Ward dendrogram, for comparison against pystylo.
suppressMessages(library(stylo))

root <- "C:/Users/markj/coding/github/pystylo/validation/novels"
corpus_dir <- file.path(root, "corpus")
dir.create(corpus_dir, recursive = TRUE, showWarnings = FALSE)

data(novels)
for (nm in names(novels)) {
  writeLines(novels[[nm]], file.path(corpus_dir, paste0(nm, ".txt")))
}

parsed <- load.corpus.and.parse(
  files = "all", corpus.dir = corpus_dir, corpus.lang = "English.all",
  features = "w", ngram.size = 1, preserve.case = FALSE
)
freq_list <- make.frequency.list(parsed, head = 100)
freqs <- make.table.of.frequencies(parsed, features = freq_list, relative = TRUE)

for (m in c("dist.delta", "dist.wurzburg")) {
  d <- as.matrix(getFromNamespace(m, "stylo")(freqs))
  write.csv(d, file.path(root, sprintf("%s_mfw100.csv", sub("dist\\.", "", m))))
}

d <- getFromNamespace("dist.wurzburg", "stylo")(freqs)
png(file.path(root, "stylo_dendrogram.png"), width = 1100, height = 700, res = 130)
plot(hclust(d, method = "ward.D"), main = "R stylo - Wurzburg (Cosine Delta), 100 MFW, Ward",
     xlab = "", sub = "")
dev.off()

# stylo artifacts dumped into the working dir, if any.
file.remove(Filter(file.exists, c("table_with_frequencies.txt", "wordlist.txt")))
cat("R stylo: wrote delta_mfw100.csv, wurzburg_mfw100.csv, stylo_dendrogram.png\n")

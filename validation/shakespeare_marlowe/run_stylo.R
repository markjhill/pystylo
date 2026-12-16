#!/usr/bin/env Rscript
# Contrastive analysis (Craig's Zeta) of Shakespeare vs Marlowe via stylo's
# oppose(). Writes the preferred (Shakespeare-distinctive) and avoided
# (Marlowe-distinctive) word lists with their zeta scores, for comparison
# against pystylo's oppose().
suppressMessages(library(stylo))

root <- "C:/Users/markj/coding/github/pystylo/validation/shakespeare_marlowe"
setwd(file.path(root, "corpus"))

res <- oppose(
  gui = FALSE,
  primary.corpus.dir = "shakespeare",
  secondary.corpus.dir = "marlowe",
  text.slice.length = 3000,
  text.slice.overlap = 0,
  oppose.method = "craig.zeta",
  write.png.file = FALSE
)

cat("=== names(res) ===\n"); print(names(res))
cat("=== str(res) ===\n"); str(res, max.level = 1)

dump <- function(obj, path) {
  if (is.null(obj)) return(invisible())
  if (!is.null(names(obj)) && is.numeric(obj)) {
    df <- data.frame(word = names(obj), score = as.numeric(obj))
  } else {
    df <- data.frame(word = as.character(obj))
  }
  write.csv(df, path, row.names = FALSE)
  cat("wrote", nrow(df), "->", basename(path), "\n")
}
dump(res$words.preferred.scores, file.path(root, "stylo_preferred.csv"))
dump(res$words.avoided.scores, file.path(root, "stylo_avoided.csv"))

file.remove(Filter(file.exists, c("oppose_config.txt", "words_preferred.txt",
  "words_avoided.txt", "words_preferred_and_avoided.txt",
  "table_with_frequencies.txt", "wordlist.txt", "Rplots.pdf")))

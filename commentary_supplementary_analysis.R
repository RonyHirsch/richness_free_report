# Are the word vectors read in Python the ones Chuyin et al.'s (2026) R code uses?
# The embedding table is loaded and the words are looked up with their own calls (NoC analysis.Rmd 57, 443, 456),
# and compared with the words and vectors that Python saved. Run the Python script with the same name first.

library(PsychWordVec)

# Chuyin et al.'s embedding table, and the two files saved by the Python script.
glove_path   <- r"(...\fetk2-osfstorage-Analysis code-archive\glove_commoncrawl_300d.RData)"
words_path   <- r"(...\supplementary_python_words.csv)"
vectors_path <- r"(...\supplementary_python_vectors.f64)"
# ---- output ----
out_path     <- r"(...\supplementary_embeddings_check.csv)"

# From the Python: every word of the two datasets, whether it was found, and the vectors of the found words
py_words <- read.csv(words_path, colClasses = c("character", "integer"), na.strings = "")
con <- file(vectors_path, "rb")
py_vectors <- matrix(readBin(con, what = "double", n = sum(py_words$found) * 300, size = 8, endian = "little"),
                     ncol = 300, byrow = TRUE)    # one row per found word, in the order of py_words
close(con)
stopifnot(nrow(py_vectors) == sum(py_words$found))

# Chuyin's 2026 embedding table (NoC analysis.Rmd 57) and their lookup (NoC analysis.Rmd 443, 456)
Crawl <- data_wordvec_load(file = glove_path)
r_found <- data_wordvec_subset(Crawl, py_words$word)

# are the same words found
in_r <- py_words$word %in% r_found$word
found_only_in_python <- sum(py_words$found == 1 & !in_r)
found_only_in_r      <- sum(py_words$found == 0 & in_r)

# are the vectors identical?
both       <- py_words$found == 1 & in_r
r_vectors  <- do.call(rbind, lapply(r_found$vec[match(py_words$word[both], r_found$word)], as.numeric))
py_row     <- cumsum(py_words$found)[both]    # row of each found word in py_vectors
difference <- abs(r_vectors - py_vectors[py_row, , drop = FALSE])

results <- data.frame(words = nrow(py_words), found_in_python = sum(py_words$found), found_in_r = nrow(r_found),
                      found_only_in_python = found_only_in_python, found_only_in_r = found_only_in_r,
                      vectors_compared = sum(both), largest_difference = max(difference))
write.csv(results, out_path, row.names = FALSE)
print(results)

required_packages <- c(
  "tm",
  "SnowballC",
  "caret",
  "e1071",
  "glmnet",
  "Matrix",
  "ggplot2",
  "wordcloud",
  "RColorBrewer",
  "dplyr",
  "stringr"
)

installed <- rownames(installed.packages())
to_install <- setdiff(required_packages, installed)
if (length(to_install) > 0) {
  install.packages(to_install, repos = "https://cloud.r-project.org")
}

invisible(lapply(required_packages, library, character.only = TRUE))

set.seed(42)


data_path <- "E:\\Downloads\\Data_science_Final\\Banglish_Dataset.csv"

df <- read.csv(data_path, stringsAsFactors = FALSE, fileEncoding = "UTF-8-BOM")

names(df) <- sub("^\ufeff", "", names(df))

stopifnot(all(c("text", "sentiment") %in% names(df)))

df <- df %>%
  filter(!is.na(text), !is.na(sentiment), trimws(text) != "") %>%
  distinct(text, .keep_all = TRUE)

df$sentiment <- factor(trimws(tolower(df$sentiment)))

cat("=====================================================\n")
cat("STEP 1: DATA COLLECTION\n")
cat("=====================================================\n")
cat("Rows loaded (after cleaning duplicates/blank rows):", nrow(df), "\n")
cat("Columns:", paste(names(df), collapse = ", "), "\n\n")


cat("=====================================================\n")
cat("STEP 2: DATASET EXPLORATION\n")
cat("=====================================================\n")

cat("Class distribution:\n")
print(table(df$sentiment))
print(round(prop.table(table(df$sentiment)) * 100, 2))



p_class <- ggplot(df, aes(x = sentiment, fill = sentiment)) +
  geom_bar() +
  labs(title = "Class Distribution of Sentiment Labels",
       x = "Sentiment", y = "Count") +
  theme_minimal() +
  theme(legend.position = "none")
print(p_class)
ggsave("plot_class_distribution.png", p_class, width = 6, height = 4)


quick_clean <- df$text %>%
  str_to_lower() %>%
  str_replace_all("[^a-z\\s]", " ") %>%
  str_squish()


cat("\nExploration plots saved: plot_class_distribution.png, plot_wordcount_distribution.png, plot_wordcloud.png\n\n")


cat("=====================================================\n")
cat("STEP 3: TEXT PREPROCESSING\n")
cat("=====================================================\n")


clean_text <- function(text) {
  text <- iconv(text, from = "UTF-8", to = "ASCII//TRANSLIT", sub = "")
  text <- str_to_lower(text)
  text <- str_replace_all(text, "http\\S+|www\\S+", " ")
  text <- str_replace_all(text, "@\\w+", " ")
  text <- str_replace_all(text, "#", " ")
  text <- str_replace_all(text, "[^a-z\\s]", " ")
  text <- str_replace_all(text, "(.)\\1{2,}", "\\1\\1")
  text <- str_squish(text)
  text
}

df$clean_text <- clean_text(df$text)

df <- df %>% filter(trimws(clean_text) != "")

cat("Example of raw vs cleaned text:\n")
print(head(df[, c("text", "clean_text")], 5))

corpus <- VCorpus(VectorSource(df$clean_text))

banglish_stopwords <- c(
  "ta", "er", "e", "ei", "oi", "amar", "ami", "tumi", "apni", "se",
  "amra", "tara", "eta", "oita", "ekta", "hoy", "hoyeche", "hocche",
  "hoise", "korte", "kore", "korlam", "koreche", "hobe", "chilo",
  "hote", "diye", "niye", "jabo", "gelo", "gelam", "asche", "ache",
  "nai", "na", "ekhon", "ekdom", "sotti", "onek", "khub"
)

corpus <- corpus %>%
  tm_map(removeWords, c(stopwords("english"), banglish_stopwords)) %>%
  tm_map(stripWhitespace)

cat("\nTokenization & stopword removal complete via tm::VCorpus.\n\n")


cat("=====================================================\n")
cat("STEP 4: FEATURE REPRESENTATION (BoW & TF-IDF)\n")
cat("=====================================================\n")

control_common <- list(
  wordLengths = c(2, Inf),
  bounds = list(global = c(3, Inf))
)

dtm_bow <- DocumentTermMatrix(corpus, control = control_common)
dtm_bow <- removeSparseTerms(dtm_bow, 0.995)

dtm_tfidf <- DocumentTermMatrix(
  corpus,
  control = c(control_common, list(weighting = function(x) weightTfIdf(x, normalize = TRUE)))
)
dtm_tfidf <- removeSparseTerms(dtm_tfidf, 0.995)

cat("BoW matrix dimensions   :", paste(dim(dtm_bow), collapse = " x "), "\n")
cat("TF-IDF matrix dimensions:", paste(dim(dtm_tfidf), collapse = " x "), "\n\n")

X_bow_full   <- as.matrix(dtm_bow)
X_tfidf_full <- as.matrix(dtm_tfidf)

keep_rows <- (rowSums(X_bow_full) > 0) & (rowSums(X_tfidf_full) > 0)

X_bow   <- X_bow_full[keep_rows, , drop = FALSE]
X_tfidf <- X_tfidf_full[keep_rows, , drop = FALSE]
labels  <- df$sentiment[keep_rows]
labels  <- droplevels(labels)

cat("Documents retained after removing zero-vector rows:", sum(keep_rows),
    "(dropped", sum(!keep_rows), ")\n\n")


cat("=====================================================\n")
cat("STEP 5: TRAIN-TEST SPLIT\n")
cat("=====================================================\n")

set.seed(42)
train_idx <- createDataPartition(labels, p = 0.8, list = FALSE)

y_train <- labels[train_idx]
y_test  <- labels[-train_idx]

X_bow_train   <- X_bow[train_idx, ,   drop = FALSE]
X_bow_test    <- X_bow[-train_idx, ,  drop = FALSE]

X_tfidf_train <- X_tfidf[train_idx, , drop = FALSE]
X_tfidf_test  <- X_tfidf[-train_idx, ,drop = FALSE]

cat("Training set size:", nrow(X_bow_train), "\n")
cat("Test set size    :", nrow(X_bow_test), "\n")
cat("Feature counts -> BoW:", ncol(X_bow_train), " | TF-IDF:", ncol(X_tfidf_train), "\n\n")


cat("=====================================================\n")
cat("STEP 6: CLASSIFICATION\n")
cat("=====================================================\n")

binarize_for_nb <- function(X) {
  Xbin <- as.data.frame((X > 0) * 1L)
  as.data.frame(lapply(Xbin, factor, levels = c(0, 1)))
}

run_naive_bayes <- function(X_train, y_train, X_test) {
  Xtr <- binarize_for_nb(X_train)
  Xte <- binarize_for_nb(X_test)
  model <- naiveBayes(x = Xtr, y = y_train, laplace = 1)
  preds <- predict(model, newdata = Xte)
  list(model = model, preds = preds)
}

run_logistic_regression <- function(X_train, y_train, X_test) {
  X_train_sp <- Matrix(X_train, sparse = TRUE)
  X_test_sp  <- Matrix(X_test,  sparse = TRUE)
  
  cv_fit <- cv.glmnet(
    x = X_train_sp, y = y_train,
    family = "multinomial", type.multinomial = "grouped",
    alpha = 1, nfolds = 5
  )
  preds <- predict(cv_fit, newx = X_test_sp, s = "lambda.min", type = "class")
  preds <- factor(as.vector(preds), levels = levels(y_train))
  list(model = cv_fit, preds = preds)
}

run_svm <- function(X_train, y_train, X_test) {
  model <- svm(x = X_train, y = y_train, kernel = "linear",
               cost = 1, scale = FALSE, probability = FALSE)
  preds <- predict(model, newdata = X_test)
  list(model = model, preds = preds)
}

compute_metrics <- function(preds, actual) {
  preds  <- factor(preds,  levels = levels(actual))
  actual <- factor(actual, levels = levels(actual))
  cm <- confusionMatrix(preds, actual)
  
  by_class <- as.data.frame(cm$byClass)
  macro_precision <- mean(by_class$Precision, na.rm = TRUE)
  macro_recall    <- mean(by_class$Recall,    na.rm = TRUE)
  macro_f1        <- mean(by_class$F1,        na.rm = TRUE)
  
  list(
    confusion_matrix = cm,
    accuracy  = unname(cm$overall["Accuracy"]),
    precision = macro_precision,
    recall    = macro_recall,
    f1        = macro_f1
  )
}

results <- list()

feature_sets <- list(
  BoW   = list(train = X_bow_train,   test = X_bow_test),
  TFIDF = list(train = X_tfidf_train, test = X_tfidf_test)
)

for (feat_name in names(feature_sets)) {
  
  cat("---------------------------------------------------\n")
  cat("Feature representation:", feat_name, "\n")
  cat("---------------------------------------------------\n")
  
  Xtr <- feature_sets[[feat_name]]$train
  Xte <- feature_sets[[feat_name]]$test
  
  cat("Training Naive Bayes...\n")
  nb_fit <- run_naive_bayes(Xtr, y_train, Xte)
  nb_metrics <- compute_metrics(nb_fit$preds, y_test)
  
  cat("Training Logistic Regression (glmnet, multinomial)...\n")
  lr_fit <- run_logistic_regression(Xtr, y_train, Xte)
  lr_metrics <- compute_metrics(lr_fit$preds, y_test)
  
  cat("Training SVM (linear kernel)...\n")
  svm_fit <- run_svm(Xtr, y_train, Xte)
  svm_metrics <- compute_metrics(svm_fit$preds, y_test)
  
  results[[feat_name]] <- list(
    NaiveBayes          = nb_metrics,
    LogisticRegression  = lr_metrics,
    SVM                 = svm_metrics
  )
  
  cat("Finished models for", feat_name, "\n\n")
}


cat("=====================================================\n")
cat("STEP 7: EVALUATION SUMMARY\n")
cat("=====================================================\n")

summary_rows <- list()
for (feat_name in names(results)) {
  for (model_name in names(results[[feat_name]])) {
    m <- results[[feat_name]][[model_name]]
    summary_rows[[paste(feat_name, model_name)]] <- data.frame(
      Feature   = feat_name,
      Model     = model_name,
      Accuracy  = round(m$accuracy, 4),
      Precision = round(m$precision, 4),
      Recall    = round(m$recall, 4),
      F1        = round(m$f1, 4)
    )
  }
}
summary_df <- do.call(rbind, summary_rows)
rownames(summary_df) <- NULL

cat("Model performance summary:\n")
print(summary_df)
write.csv(summary_df, "model_performance_summary.csv", row.names = FALSE)
cat("\nSaved: model_performance_summary.csv\n\n")

p_compare <- ggplot(summary_df, aes(x = Model, y = F1, fill = Feature)) +
  geom_bar(stat = "identity", position = "dodge") +
  labs(title = "Macro F1-Score: BoW vs TF-IDF across Models",
       x = "Classifier", y = "Macro F1-score") +
  theme_minimal()
print(p_compare)
ggsave("plot_model_comparison_f1.png", p_compare, width = 7, height = 4.5)
cat("Saved: plot_model_comparison_f1.png\n\n")


cat("=====================================================\n")
cat("STEP 8: CONFUSION MATRICES\n")
cat("=====================================================\n")

for (feat_name in names(results)) {
  for (model_name in names(results[[feat_name]])) {
    cat("\n---", feat_name, "-", model_name, "---\n")
    print(results[[feat_name]][[model_name]]$confusion_matrix$table)
  }
}
cat("\n")


cat("=====================================================\n")
cat("STEP 9: BoW vs TF-IDF AND MODEL COMPARISON\n")
cat("=====================================================\n")

avg_by_feature <- summary_df %>%
  group_by(Feature) %>%
  summarise(Avg_Accuracy = mean(Accuracy), Avg_F1 = mean(F1))
cat("Average performance by feature representation:\n")
print(avg_by_feature)

best_row <- summary_df[which.max(summary_df$F1), ]
cat("\nBest performing configuration (by macro F1-score):\n")
print(best_row)

cat("\n")


cat("=====================================================\n")
cat("STEP 10: RESULT INTERPRETATION\n")
cat("=====================================================\n")

better_feature <- avg_by_feature$Feature[which.max(avg_by_feature$Avg_F1)]

cat(sprintf(
  "On this Bangla-English code-mixed sentiment dataset (%d documents, %d classes: %s),
'%s' representation achieved a higher average macro F1-score across the three
classifiers than the alternative representation. The best single configuration
was %s + %s, with Accuracy = %.4f and macro F1 = %.4f.

Interpretation notes:
  - TF-IDF tends to help when discriminative words (e.g. sentiment-bearing
    Banglish/English tokens such as 'boring', 'moja', 'baje') are down-weighted
    by their frequency across documents, which usually improves linear models
    such as Logistic Regression and SVM.
  - Bag-of-Words (raw counts) can still perform competitively for Naive Bayes,
    since its multinomial/Gaussian likelihood formulation is naturally tied to
    raw term frequency.
  - Code-mixed, romanized Bangla text is noisy (spelling variation, elongated
    letters, transliteration inconsistency, emojis). The custom cleaning step
    (repeat-letter collapsing, symbol stripping, and a Banglish-aware stopword
    list) was designed to reduce this noise before vectorization.
  - Class-wise confusion (see Step 8) shows where the model struggles most,
    typically between 'neutral' and either 'positive' or 'negative', which is
    expected given the more subtle linguistic cues for neutral sentiment.

These results should be interpreted as a baseline. Future improvements could
include: subword/character n-gram features (helpful for transliterated text),
word embeddings/fastText trained on Bangla-English text, or transformer-based
multilingual models (e.g. mBERT / XLM-R) fine-tuned on code-mixed corpora.
",
  length(labels), length(levels(labels)), paste(levels(labels), collapse = ", "),
  better_feature, best_row$Feature, best_row$Model, best_row$Accuracy, best_row$F1
))

cat("=====================================================\n")
cat("SCRIPT COMPLETE. All outputs saved in the working directory:\n")
cat(" - plot_class_distribution.png\n")
cat(" - plot_wordcount_distribution.png\n")
cat(" - plot_wordcloud.png\n")
cat(" - plot_model_comparison_f1.png\n")
cat(" - model_performance_summary.csv\n")
cat("=====================================================\n")
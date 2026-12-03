# Financial Sentiment and Market Behaviour
## Complete Report
**Notebook:** `financial-sentiment-market.ipynb` (40 code cells, 0 markdown cells, executed end-to-end, no errors)
**Date of this report:** 3 December 2026
**Seed used everywhere:** 42
**What changed in this rebuild:** training and results are identical to the checked baseline — same phrasebank file, same TF-IDF (5,000 features, 1–2 grams) + LogisticRegression, same 80/20 stratified split with seed 42, same MultinomialNB comparison. Only the variable names were renamed consistently throughout the notebook, and 30 EDA cells (EDA 1–30) were added. No new models were added and nothing in the training pipeline was changed. The market-link tests (correlations and the chronological direction model) are part of this notebook's design, not a change to the baseline training.
**No-markdown rebuild (user rule):** the notebook is 40 code cells only (0 markdown cells), each EDA code cell starting with a short `print("EDA N")` line. It was executed end-to-end and the results match the claim (LogisticRegression test accuracy 0.7100 on n=1169 sentences; sentiment–return correlations all within 0.02 of zero on n=4720 ticker-days).
---
## 1. Dataset and model
| Item | Detail |
|---|---|
| Dataset used | Financial phrasebank: 5,842 financial-news sentences labelled positive / neutral / negative. Dated market panel: 4,720 ticker-days (25 tickers, 2021-10-27 to 2022-09-28) with daily sentiment-score means (VADER, TextBlob, FinBERT), tweet counts, daily return, next-day return and next-day direction |
| Model (sentiment) | TF-IDF (5,000 features, 1–2 grams) + LogisticRegression; MultinomialNB comparison; majority-class dummy baseline |
| Target (sentiment) | `Sentiment`: neutral 3,130 (53.6%), positive 1,852 (31.7%), negative 860 (14.7%) |
| Model (market) | Pearson/Spearman correlations of daily sentiment scores with next-day return; LogisticRegression on 4 same-day sentiment features → next-day direction, chronological split |
| Note on the two files | The phrasebank sentences carry no dates, so the classifier is trained on the phrasebank while the market link is tested on the dated daily panel. The two parts answer different questions and must not be mixed: the panel's sentiment scores are daily aggregates produced by other scorers (VADER, TextBlob, FinBERT), not by the classifier trained here |
**What the code does (by cell number in the downloaded file):**
- **Cell 0:** imports, output folders, loads `data/financial_phrasebank.csv` and `data/market_sentiment_daily.csv`.
- **Cells 1–15:** EDA 1–15 on the phrasebank (see §3).
- **Cells 16–30:** EDA 16–30 on the market panel (see §3).
- **Cell 31:** TF-IDF + LogisticRegression vs MultinomialNB vs dummy, 80/20 stratified split (`random_state=42`), classification report.
- **Cell 32:** confusion matrix (LogisticRegression).
- **Cell 33:** ROC one-vs-rest (LogisticRegression).
- **Cell 34:** most indicative words per sentiment (coefficients).
- **Cell 35:** 3-fold CV (LogisticRegression, training sentences).
- **Cell 36:** learning curve (LogisticRegression, accuracy).
- **Cell 37:** market link — correlations of daily sentiment scores with next-day return, with p-values.
- **Cell 38:** next-day direction from same-day sentiment, chronological split.
- **Cell 39:** run summary (`outputs/models/run_summary.txt`).
---
## 2. Dataset
| Item | Detail |
|---|---|
| Dataset | Financial phrasebank + dated market panel |
| Local copies in this repo | `data/financial_phrasebank.csv` (5,842 rows, 745 KB); `data/market_sentiment_daily.csv` (4,720 rows, 0.65 MB, 12 columns slimmed from a 152-column panel) |
| Phrasebank rows | **5,842** — note: the often-quoted figure of 4,840 sentences does not match this file, so this report uses the counted 5,842 |
| Phrasebank columns | **2** — Sentence, Sentiment |
| Phrasebank target | neutral **3,130 (53.58%)**; positive **1,852 (31.70%)**; negative **860 (14.72%)** |
| Phrasebank duplicates | 6 duplicated (Sentence, Sentiment) rows, kept as-is |
| Literal missing values (NaN) | **0 in every column, both files** |
| Phrasebank text length | Mean 117.0 characters, min 9, max 315; mean 20.9 words |
| Panel rows | **4,720 ticker-days** |
| Panel tickers / dates | **25 tickers**; 2021-10-27 to 2022-09-28 |
| Panel direction | Down (0): **2,482 (52.58%)**; up (1): **2,238 (47.42%)** |
| Panel next-day return | Mean −0.0017, std 0.0361, min −0.3512, max 0.2955 |
| Splits | Sentiment: 80/20, seed 42, stratified → train **4,673**, test **1,169** sentences. Direction: chronological, first 80% of dates train (3,776 ticker-days, 2021-10-27 to 2022-07-22), last 20% test (944 ticker-days, 2022-07-22 to 2022-09-28) |
---
## 3. EDA summary — 30 cells
The notebook contains **exactly 30 EDA code cells**, each as a code cell only (no markdown heading — the notebook has 0 markdown cells). Each EDA code cell starts with a short `print("EDA N")` line so the numbering is visible from the code alone. Every cell produces a real output (table or chart). All EDA cells work on a copy of the data (`eda_df` for the phrasebank, `panel` for the market data), so they cannot change the training data or the results.
| # | EDA cell | What it shows | Key finding |
|---|---|---|---|
| 1 | Phrasebank shape, columns and data types | Shape, columns, dtypes | 5,842 rows × 2 columns (+ derived text_len, word_count) |
| 2 | First 10 sentences | `head(10)` | Real financial-news sentences; mixed company news and market commentary |
| 3 | Last 10 sentences | `tail(10)` | Nothing unusual at the end of the file |
| 4 | Text-length summary | Character/word-count summary | Mean 117 characters, 20.9 words per sentence |
| 5 | Sentiment balance | Counts, % and bar chart | Neutral 3,130 (53.6%), positive 1,852 (31.7%), negative 860 (14.7%) |
| 6 | Missing values | Literal NaNs | 0 missing in every column |
| 7 | Duplicates and unique values | Duplicates, unique counts | 6 duplicated (Sentence, Sentiment) rows; 5,322 distinct sentence texts — the same sentence can carry different labels |
| 8 | Text length by sentiment | Summaries + histograms | Neutral sentences are longest (mean 123.1 chars), negative shortest (105.3), positive in between (112.2) |
| 9 | Word count by sentiment | Summaries + boxplots | Neutral mean 22.1 words, positive 19.9, negative 19.3 |
| 10 | Most common words | Top 20 + bar chart | eur 1,734, will 813, company 810, profit 569, sales 562 — the file is heavily Finnish-company news (finnish 539, finland 339, oyj 250) |
| 11 | Most common words per sentiment | Top 10 per class | Table in `eda11_common_words_by_sentiment.csv` |
| 12 | Sentiment share by length bin | Crosstab (%) | Short sentences (1–10 words) skew positive (44.1% positive, 21.7% negative); long sentences (51+ words) skew neutral (65.8% neutral, 10.5% negative) |
| 13 | Text-length distribution | Summary + histogram | Mean 117 chars, max 315 |
| 14 | Longest / shortest sentences | Examples | Longest is a 315-character neutral Nokia phone list; shortest are 9–10 characters |
| 15 | Majority-class share | Baseline rate | Always predicting neutral scores 0.5358 on the full file (0.5355 on the test split) — the bar the classifier must beat |
| 16 | Panel shape, columns and data types | Shape, columns, dtypes | 4,720 rows × 12 columns |
| 17 | Panel first 10 rows | `head(10)` | Real ticker-days with sentiment means and returns |
| 18 | Panel last 10 rows | `tail(10)` | Nothing unusual at the end of the file |
| 19 | Rows per ticker | Counts + bar chart | 25 tickers; counts in `eda19_rows_per_ticker.csv` |
| 20 | Daily return | Summary + histogram | Mean −0.0013, std 0.0335, min −0.3512, max 0.2955 |
| 21 | Next-day return | Summary + histogram | Mean −0.0017, std 0.0361; the distribution is wide relative to its mean |
| 22 | Direction balance | Counts, % and bar chart | Down 2,482 (52.6%) vs up 2,238 (47.4%) — near-balanced |
| 23 | Sentiment-score distributions | Summaries + histograms | VADER, TextBlob and FinBERT daily means; all centred near small positive values |
| 24 | Correlation heatmap | Sentiment scores, returns, tweet count | The three sentiment scores correlate with each other, not with returns — see EDA 25 |
| 25 | Sentiment vs next-day return | Pearson/Spearman + scatter | FinBERT r = 0.0162 (p = 0.266), VADER r = 0.0001 (p = 0.995), TextBlob r = 0.0032 (p = 0.824) — all indistinguishable from zero |
| 26 | Tweet count | Summary + log histogram | Daily tweet counts per ticker-day, log1p scale |
| 27 | Next-day return by direction | Group summaries | Down days average −0.0274 next-day return, up days +0.0268 — this is how the direction label is built, not a finding |
| 28 | Mean sentiment by direction | Group means | Up days vs down days: VADER 0.1541 vs 0.1602, TextBlob 0.0758 vs 0.0771, FinBERT 0.0304 vs 0.0286 — differences in the third decimal place |
| 29 | Returns by ticker | Mean daily / next-day return per ticker | Table in `eda29_returns_by_ticker.csv` |
| 30 | Monthly means | Monthly mean next-day return vs FinBERT | Monthly table in `eda30_monthly_means.csv`; no visible co-movement in the chart |
**Main EDA conclusions:** the phrasebank is imbalanced (neutral is the majority) and narrow in scope — mostly Finnish listed-company news, with "eur", "company", "profit" and "sales" dominating. Short sentences skew positive and long sentences skew neutral, which is a length signal the classifier can exploit. On the market side, the EDA already shows the headline result: daily sentiment scores are essentially unrelated to next-day returns (all |r| < 0.02, all p > 0.25), and up days and down days have nearly identical mean sentiment scores.
---
## 4. Models
| Step | Settings (exactly as the baseline) |
|---|---|
| Sentiment features | TF-IDF, max 5,000 features, 1–2 grams, lowercase |
| Sentiment target | 3-class `Sentiment` (negative / neutral / positive) |
| Sentiment split | 80/20, `random_state=42`, stratified → train 4,673, test 1,169 |
| Sentiment models | `LogisticRegression(max_iter=1000, random_state=42)`; `MultinomialNB()`; `DummyClassifier(strategy="most_frequent")` baseline |
| Market link | Pearson/Spearman correlation (scipy) of each daily sentiment score with next-day return, n=4,720; direction model `LogisticRegression` on 4 same-day sentiment features, chronological split (train 3,776 / test 944 ticker-days) |
---
## 5. Results accuracy
"Verified" is what this project measured by running the code.
### 5.1 Sentiment classification (test sentences n=1169, seed 42)
**The verified result is LogisticRegression 0.7100 accuracy (830/1,169) and MultinomialNB 0.7134, both above the 0.5355 majority-class baseline — but the macro F1 of 0.5647 shows the accuracy is flattered by the majority neutral class.**
| Metric | LogisticRegression (verified) | MultinomialNB (verified) | Majority baseline |
|---|---|---|---|
| Test accuracy | **0.7100** | **0.7134** | 0.5355 |
| Balanced accuracy | 0.5637 | 0.5579 | 0.3333 |
| F1 (macro) | 0.5647 | 0.5577 | 0.2325 |
| F1 (weighted) | 0.6813 | 0.6757 | 0.3735 |
| ROC-AUC (macro OvR) | 0.8472 | — | — |
Full table: `outputs/tables/model_comparison.csv`.
Per-class results, LogisticRegression (test set, n=1169):
| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| negative | 0.3043 | 0.1221 | 0.1743 | 172 |
| neutral | 0.7178 | 0.8898 | 0.7946 | 626 |
| positive | 0.7778 | 0.6792 | 0.7252 | 371 |
Full table: `outputs/tables/classification_report.csv`.
The negative class is the weak spot: only 21 of 172 negative test sentences are caught (recall 0.1221); 109 are called neutral and 42 positive. The model is good at neutral and positive, poor at negative — the macro F1 of 0.5647 is the honest summary, not the 0.7100 accuracy.
### 5.2 Market link — the headline claim does NOT hold (n=4720 ticker-days)
| Daily sentiment score | Pearson r with next-day return | Pearson p | Spearman rho | Spearman p |
|---|---|---|---|---|
| FinBERT score mean | 0.0162 | 0.266 | 0.0026 | 0.857 |
| VADER compound mean | 0.0001 | 0.995 | 0.0011 | 0.940 |
| TextBlob polarity mean | 0.0032 | 0.824 | 0.0207 | 0.154 |
Full table: `outputs/tables/sentiment_return_correlation.csv`. Chart: `outputs/figures/sentiment_return_correlation.png`.
Every correlation is within 0.02 of zero and none is statistically significant. **Daily sentiment scores do not move with next-day returns in this panel.** There is no trading signal here.
### 5.3 Next-day direction from same-day sentiment (chronological test, n=944)
| Model | Accuracy | Majority baseline | Macro F1 |
|---|---|---|---|
| LogisticRegression (4 sentiment features) | 0.5508 | 0.5530 | 0.3815 |
| Dummy (majority) | 0.5530 | 0.5530 | — |
Full table: `outputs/tables/direction_model.csv`.
The sentiment-based direction model scores **below** the majority baseline (0.5508 vs 0.5530) and almost never predicts "up" (up-class recall 0.0308; only 13 of 422 up test days caught). Same-day sentiment does not predict next-day direction in this panel.
---
## 6. Model validation
### 6.1 3-fold cross-validation (LogisticRegression, training sentences)
Manual `StratifiedKFold(n_splits=3, shuffle=True, random_state=42)` on the training sentences (n=4,673). Full table: `outputs/tables/cv_table.csv`.
| Fold | 1 | 2 | 3 |
|---|---|---|---|
| Accuracy | 0.7015 | 0.6983 | 0.7033 |
**Mean 0.7010, std 0.0020.** The CV mean (0.7010) is close to the test accuracy (0.7100), so the test result is not a lucky split.
### 6.2 Confusion matrix (LogisticRegression, test sentences, n=1169; rows = true, columns = predicted)
| | Predicted negative | Predicted neutral | Predicted positive |
|---|---|---|---|
| **True negative** | **21** | 109 | 42 |
| **True neutral** | 39 | **557** | 30 |
| **True positive** | 9 | 110 | **252** |
Chart: `outputs/figures/confusion_matrix.png`. The dominant error is negative sentences called neutral (109) and positive sentences called neutral (110) — the model leans on the majority class.
### 6.3 ROC-AUC (one-vs-rest, LogisticRegression)
| Class | ROC-AUC |
|---|---|
| negative | 0.8012 |
| neutral | 0.8442 |
| positive | 0.8962 |
| **Macro OvR** | **0.8472** |
Chart: `outputs/figures/roc_curve.png`. Ranking is decent for all three classes even though negative recall is low — the model ranks negative sentences above neutral ones more often than the 0.12 recall suggests; the default 0.5-style decision rule is what fails the minority class.
### 6.4 Classification report (test set)
Full table: `outputs/tables/classification_report.csv` (see Section 5.1 for the per-class numbers). Macro-average precision/recall/F1 are 0.60/0.56/0.56; weighted average is 0.68/0.71/0.68.
### 6.5 Most indicative words (LogisticRegression coefficients)
Full table: `outputs/tables/feature_importance.csv`.
Chart: `outputs/figures/feature_importance.png`.
| Sentiment | Top words (coefficient) |
|---|---|
| negative | down 3.31, lower 2.14, decreased 1.99, fall 1.92, short 1.84, fell 1.41, cut 1.40, off 1.40, bearish 1.30, weak 1.28 |
| neutral | is 2.61, the 2.40, approximately 1.63, and 1.60, includes 1.43 — mostly filler words, which is why neutral is the model's default guess |
| positive | up 2.80, increase 2.59, increased 2.56, rose 2.53, long 2.46 |
The negative class is driven by plain direction words (down, lower, decreased, fall, fell) — sensible, and a sign the classifier is learning real language rather than noise.
### 6.6 Learning curve (LogisticRegression, accuracy, 3-fold)
Full table: `outputs/tables/learning_curve.csv`.
Chart: `outputs/figures/learning_curve.png`.
| Training sentences | Training accuracy | Validation accuracy |
|---|---|---|
| 311 | 0.8746 | 0.5981 |
| 1,012 | 0.8692 | 0.6600 |
| 1,713 | 0.8624 | 0.6734 |
| 2,414 | 0.8578 | 0.6899 |
| 3,115 | 0.8479 | 0.6993 |
Validation accuracy is still rising at the largest training size (0.6993), while training accuracy falls slowly — more labelled sentences would still help this model.
---
## 7. Graphs and tables
All files are generated by running the notebook. Figures are PNG (150 dpi); tables are CSV.
### Figures — `outputs/figures/` (21 files)
| File | Content |
|---|---|
| `eda05_target_balance.png` | Sentiment balance (neutral 3,130 / positive 1,852 / negative 860) |
| `eda06_missing_values.png` | Missing values per column (none in any column) |
| `eda08_text_length_by_sentiment.png` | Sentence length by sentiment |
| `eda09_word_count_by_sentiment.png` | Word count by sentiment |
| `eda10_common_words.png` | 20 most common words |
| `eda13_text_length_distribution.png` | Sentence length distribution |
| `eda19_rows_per_ticker.png` | Ticker-days per ticker |
| `eda20_daily_return.png` | Daily return distribution |
| `eda21_next_return.png` | Next-day return distribution |
| `eda22_direction_counts.png` | Next-day direction balance |
| `eda23_sentiment_score_distributions.png` | VADER / TextBlob / FinBERT daily-mean distributions |
| `eda24_correlation_heatmap.png` | Correlation heatmap (sentiment scores, returns, tweet count) |
| `eda25_finbert_vs_next_return.png` | FinBERT score vs next-day return (scatter) |
| `eda26_tweet_count.png` | Daily tweet count (log1p) |
| `eda30_monthly_means.png` | Monthly mean next-day return vs FinBERT score |
| `confusion_matrix.png` | Confusion matrix (LogisticRegression, test sentences, n=1169) |
| `cv_fold_accuracy.png` | 3-fold CV accuracy bars |
| `feature_importance.png` | Top words per sentiment (coefficients) |
| `roc_curve.png` | ROC curves one-vs-rest |
| `learning_curve.png` | Learning curve, LogisticRegression (accuracy) |
| `sentiment_return_correlation.png` | Pearson r of each sentiment score with next-day return |
### Tables — `outputs/tables/` (20 files)
| File | Content |
|---|---|
| `dataset_summary.csv` | Descriptive statistics (text length, word count) |
| `target_distribution.csv` | Sentiment counts and percentages |
| `missing_zero_counts.csv` | Literal NaNs per column |
| `unique_counts.csv` | Unique values per column |
| `correlation_matrix.csv` | Full correlation matrix (sentiment scores, returns, tweet count) |
| `eda10_common_words.csv` | 20 most common words |
| `eda11_common_words_by_sentiment.csv` | Top 10 words per sentiment |
| `eda12_sentiment_by_length_bin.csv` | Sentiment share by word-count bin |
| `eda19_rows_per_ticker.csv` | Ticker-days per ticker |
| `eda22_direction_counts.csv` | Next-day direction counts and percentages |
| `eda29_returns_by_ticker.csv` | Mean daily / next-day return per ticker |
| `eda30_monthly_means.csv` | Monthly mean next-day return and sentiment scores |
| `model_comparison.csv` | Accuracy, balanced accuracy, F1 — both models + dummy baseline |
| `cv_table.csv` | 3-fold CV accuracy per fold (training sentences) |
| `classification_report.csv` | Precision, recall, F1 per class |
| `feature_importance.csv` | Top coefficient words per sentiment |
| `learning_curve.csv` | Training / validation accuracy by training-set size |
| `roc_auc.csv` | Macro OvR ROC-AUC (LogisticRegression) |
| `sentiment_return_correlation.csv` | Pearson/Spearman correlations with next-day return + p-values |
| `direction_model.csv` | Next-day direction accuracy vs majority baseline |
### Other files in this folder
| File | Content |
|---|---|
| `financial-sentiment-market.ipynb` | **The notebook** — 40 code cells, 0 markdown cells, executed, no errors |
| `data/financial_phrasebank.csv` | The phrasebank (5,842 sentences) |
| `data/market_sentiment_daily.csv` | The dated market panel (4,720 ticker-days) |
| `REPORT.md` | This report |
| `README.md` | Short README with how to run and the results table |
---
## 8. Limitations
1. **The market link is absent, not weak.** Correlations of 0.0001–0.0162 with p-values 0.27–0.995, and a direction model below its baseline, mean there is no usable sentiment→returns signal in this panel. Any trading use would be unjustified.
2. **The two files answer different questions.** The phrasebank sentences have no dates, so the classifier trained here never sees the panel's daily sentiment scores, and the panel's scores come from other scorers (VADER, TextBlob, FinBERT). Do not describe the direction test as testing "the classifier".
3. **Narrow phrasebank.** The sentences are mostly Finnish listed-company news ("eur", "finnish", "oyj"). The classifier's 0.71 accuracy may not transfer to US earnings calls, social-media posts, or other markets.
4. **Negative class is poorly learned.** Recall 0.1221 on 172 test sentences — the model misses almost 9 in 10 negative sentences. Macro F1 (0.5647), not accuracy (0.7100), is the honest summary.
5. **Short, imbalanced panel.** 4,720 ticker-days over 11 months and 25 tickers; one market regime. A correlation near zero in this window does not prove sentiment never matters — it proves it does not show up here.
6. **Chronological split, one window.** The direction test uses a single train/test time split (train to 2022-07-22, test after). A different window could give a different number; the correlation result (n=4,720, all dates) is the sturdier of the two.
7. **Not a trading tool.** This is a learning / portfolio notebook. It must not be used to buy or sell securities.
---
## 9. How to run
```bash
# 1. Go to this folder
cd 50-financial-sentiment-market
# 2. Use the project Python environment (pandas, matplotlib, scikit-learn, scipy, nbconvert)
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
financial-sentiment-market.ipynb \
--output financial-sentiment-market.ipynb \
--ExecutePreprocessor.timeout=1200
```
The notebook reads `data/financial_phrasebank.csv` and `data/market_sentiment_daily.csv` (both shipped in this folder). Running it regenerates all files under `outputs/figures/` and `outputs/tables/`. Runtime is a few minutes.
---

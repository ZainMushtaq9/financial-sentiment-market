# Financial Sentiment Classification — and Whether It Predicts the Market

## 1. Title

Financial Sentiment Classification — and Whether It Predicts the Market: TF-IDF Text Models on Financial News Sentences, Tested Against Next-Day Returns

## 2. Abstract

This project does two things with the same sentiment idea. First it classifies financial sentences into negative, neutral or positive: 5,322 cleaned sentences, TF-IDF features (10,000 features, 1–2 grams) and three models — Logistic Regression, Multinomial Naive Bayes and LinearSVC. LinearSVC is best, with test accuracy **0.7446** on 1,065 held-out sentences, macro F1 **0.6431** and macro ROC-AUC **0.8705**, against a majority-class baseline of 0.5408. Second, it asks whether sentiment scores predict next-day market direction at all: a logistic model on seven daily sentiment features over 4,720 ticker-days scores **0.5244**, below the majority baseline of 0.5258, with ROC-AUC 0.4808 — and every sentiment–return correlation sits within 0.02 of zero. So the honest result is split: sentiment can be classified from text at 0.7446, but it does not predict next-day returns in this data. All numbers come from the executed notebook and `results_summary.csv`.

## 3. Gap

Sentiment classification work usually stops at the classifier's accuracy. That leaves the question a market reader actually cares about unanswered: does the sentiment signal move prices? A classifier at 0.7446 accuracy sounds useful until it is tested against the market it is supposed to inform. The gap here is the missing second half — the same sentiment scores, aggregated per ticker-day, tested as a predictor of next-day direction, with a majority baseline shown next to it so a score below baseline cannot hide behind accuracy alone. A second, quieter gap is the minority class: negative sentences are only 14.72% of the data, and a model can look good overall while catching almost none of them.

## 4. Innovation

The innovation is the paired design: one notebook, two evaluations of the same idea.

- **Classify, then trade-test.** The text classifier is built first (TF-IDF + three models, stratified split, macro F1 as the selection metric because the classes are imbalanced). Then the market file's precomputed daily sentiment scores (VADER, TextBlob, FinBERT) are tested as predictors of next-day direction, with correlations, a direction classifier and a majority baseline.
- **The negative class is counted, not averaged away.** Per-class recall is reported: LinearSVC catches only 37 of 118 negative sentences (recall 0.3136), even while overall accuracy is 0.7446.
- **Memorisation is disclosed, not hidden.** The winning model fits the training set at 0.9937 accuracy but tests at 0.7446 — a gap of 0.2491. Cross-validation (0.7599) agrees with the test score, so the 0.7446 is a stable estimate of what the model does on new sentences, and the training score is shown next to it so nobody mistakes memorisation for skill.

## 5. Methodology

1. **Load** the two local files: `data_financial_phrasebank.csv` (5,842 sentences, columns `Sentence` and `Sentiment`) and `data_market_sentiment_daily.csv` (4,720 ticker-days, 12 columns).
2. **Explore** the text data: class counts and shares, sentence length (characters and words) overall and per class, most common words; and the market data: tickers, date range, return distributions, target-direction balance, sentiment-score means.
3. **Clean** the sentences: strip whitespace, drop empty sentences, drop exact duplicate sentences — 5,842 rows become 5,322 (520 removed), 0 missing values, 0 duplicates left.
4. **Check the market link first, descriptively:** Pearson and Spearman correlations of each sentiment score against next-day return; monthly mean next-day returns.
5. **Split** the cleaned sentences 80/20, stratified, seed 42: train 4,257, test 1,065 (118 negative, 576 neutral, 371 positive).
6. **Baseline:** a majority-class (neutral) predictor — test accuracy 0.5408, macro F1 0.234.
7. **Train** three TF-IDF pipelines (max 10,000 features, 1–2 grams): Logistic Regression (max_iter 1000), Multinomial Naive Bayes, LinearSVC — all seed 42.
8. **Evaluate** on the test set: accuracy, balanced accuracy, macro precision/recall/F1, macro one-vs-rest ROC-AUC (LinearSVC and Logistic Regression), classification report and confusion matrix for the best model.
9. **Validate** the best model with 3-fold cross-validation on the training sentences only, plus a learning curve (3-fold, 5 training sizes).
10. **Market test:** split the 4,720 ticker-days 80/20 stratified, train a scaled Logistic Regression on the seven sentiment features, and score direction accuracy, macro F1 and ROC-AUC against the majority baseline.
11. **Inspect** the winning model's top words per class and save the comparison to `results_summary.csv`.

## 6. Dataset

Two local files, shipped alongside the notebook (not uploaded to the repository — see `UPLOAD_PLAN.md`).

| Item | Value |
|---|---|
| Sentences file | `data_financial_phrasebank.csv` — 5,842 rows, columns `Sentence`, `Sentiment` |
| Sentences after cleaning | 5,322 (520 exact-duplicate / empty rows removed) |
| Missing values (sentences) | 0 |
| Classes | neutral 3,130 (53.58%), positive 1,852 (31.70%), negative 860 (14.72%) |
| Sentence length | mean 117.02 characters, 21.00 words; shortest 9 characters ("Welcome !"), longest 315 |
| Words per sentence by class (mean) | negative 19.26, neutral 22.13, positive 19.90 |
| Unique words | 14,098 |
| Market file | `data_market_sentiment_daily.csv` — 4,720 rows, 12 columns |
| Market tickers | 25, 139–221 rows each (mean 188.8) |
| Market date range | 2021-10-27 to 2022-09-28 |
| Market missing values / exact duplicates | 0 / 0 |
| Target direction | down 2,482 (52.58%), up 2,238 (47.42%) |
| Daily return | mean −0.0013, std 0.0335, range −0.3512 to 0.2955 |
| Next-day return | mean −0.0017, std 0.0361 |
| Mean sentiment scores | VADER compound 0.1573, TextBlob polarity 0.0765, FinBERT 0.0295 |
| Mean tweet count per ticker-day | 10.63 |

![Sentence length and next-day return distributions](figures/distributions.png)

![Monthly mean next-day return](figures/monthly-next-day-return.png)

## 7. Results

All numbers below come from the executed notebook outputs and `results_summary.csv`. Nothing is estimated or rounded beyond the four decimals shown.

### Model comparison (test set, n = 1,065)

| Model | Test accuracy | Balanced accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC (macro, OvR) |
|---|---|---|---|---|---|---|
| **LinearSVC** | **0.7446** | **0.6264** | 0.6805 | 0.6264 | **0.6431** | **0.8705** |
| LogisticRegression | 0.7408 | 0.5718 | 0.7289 | 0.5718 | 0.5842 | 0.8761 |
| MultinomialNB | 0.6967 | 0.5059 | 0.7920 | 0.5059 | 0.4953 | — |
| Majority baseline (neutral) | 0.5408 | — | — | — | 0.2340 | — |

Best model by macro F1: **LinearSVC** (test accuracy 0.7446, 3-fold CV 0.7599).

### Classification report — LinearSVC, test set (n = 1,065)

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| negative | 0.5362 | 0.3136 | 0.3957 | 118 |
| neutral | 0.7760 | 0.8542 | 0.8132 | 576 |
| positive | 0.7293 | 0.7116 | 0.7203 | 371 |
| **Accuracy** | | | **0.7446** | **1,065** |
| Macro avg | 0.6805 | 0.6264 | 0.6431 | 1,065 |
| Weighted avg | 0.7332 | 0.7446 | 0.7346 | 1,065 |

Confusion matrix (rows true, cols predicted — negative, neutral, positive):

| | Pred negative | Pred neutral | Pred positive |
|---|---|---|---|
| True negative | **37** | 47 | 34 |
| True neutral | 20 | **492** | 64 |
| True positive | 12 | 95 | **264** |

Only 37 of 118 negative sentences are caught; 47 are called neutral and 34 positive. The model is good at neutral (recall 0.8542) and positive (0.7116) and weak at negative — the smallest class.

![ROC curves, one-vs-rest, LinearSVC, test set](figures/roc-curves.png)

### The market test — sentiment does not predict next-day direction

| Model | Direction accuracy | Macro F1 | ROC-AUC |
|---|---|---|---|
| Logistic Regression on 7 sentiment features | 0.5244 | 0.4034 | 0.4808 |
| Majority baseline (down) | **0.5258** | — | — |

The sentiment model scores **below** the majority baseline. The correlations say the same thing:

| Feature | Pearson r vs next-day return | Spearman r |
|---|---|---|
| vader_compound_mean | 0.0001 | 0.0011 |
| textblob_polarity_mean | 0.0032 | 0.0207 |
| finbert_score_mean | 0.0162 | 0.0026 |
| vader_strength | 0.0100 | 0.0118 |
| textblob_strength | 0.0198 | 0.0173 |
| finbert_strength | 0.0162 | 0.0026 |
| tweet_count | −0.0163 | −0.0019 |

Every sentiment–return correlation is within 0.02 of zero. Daily sentiment, as aggregated here, carries no usable next-day direction signal.

### What the winning model relies on — top words per class (LinearSVC)

| Class | Top words |
|---|---|
| negative | down, short, lower, drop, fall, bearish, decreased, below |
| neutral | is, includes, approximately, decided, the, fell, tikkurila, covers |
| positive | up, positive, increase, increased, rise, long, grew, up from |

The negative and positive lists are genuine direction words; the neutral list is mostly filler — the model recognises neutral largely by the absence of direction words, which is part of why negative sentences leak into neutral (47 of 118).

## 8. Validation

- **Cross-validation:** 3-fold CV on the 4,257 training sentences only, LinearSVC: folds 0.7512, 0.7724, 0.7562 — mean **0.7599**, std 0.009. CV and test accuracy (0.7446) agree within 0.016, so the test result is not a lucky split.
- **Train/test gap:** LinearSVC train accuracy **0.9937**, test 0.7446, gap **+0.2491**. Quality-gate reading: the TF-IDF model memorises the training sentences — with 10,000 text features and 4,257 training rows, near-perfect training fit is expected. The honest generalisation estimate is the CV/test pair (~0.75), not the training score.
- **Overfit / underfit verdict:** overfitting on the training set (gap 0.2491), but the overfitting is measured and bounded: CV ≈ test, so the reported 0.7446 is the model's real level on unseen sentences. The learning curve confirms the shape — training accuracy stays at 0.993–1.0 at every size while validation accuracy climbs steadily from 0.6277 (283 sentences) to 0.758 (2,838 sentences) and is still rising at the largest size, so more labelled sentences would help more than more model capacity.
- **Learning curve (LinearSVC, 3-fold):**

| Training sentences | Train accuracy | Validation accuracy |
|---|---|---|
| 283 | 1.0000 | 0.6277 |
| 922 | 1.0000 | 0.7014 |
| 1,560 | 0.9976 | 0.7205 |
| 2,199 | 0.9959 | 0.7454 |
| 2,838 | 0.9930 | 0.7580 |

![Learning curve — LinearSVC](figures/learning-curve.png)

- **Market-test validation:** the direction result is a negative result with two independent checks pointing the same way — correlations within 0.02 of zero and a classifier below the majority baseline (0.5244 vs 0.5258, ROC-AUC 0.4808, worse than chance). It is not a failure of tuning; there is no signal in these features at this horizon.
- **Data quality:** 0 missing values in both files; 520 duplicate/empty sentences removed before modelling; market file 0 missing, 0 exact duplicates.

## 9. Final prediction demo

The last notebook cell runs the best model (LinearSVC, test accuracy 0.7446) live on 3 held-out test sentences drawn at random (seed 42):

| # | Text (first 100 chars) | Predicted | True | Verdict |
|---|---|---|---|---|
| 1 | Janno Reiljan , a member of the Eesti Energia supervisory board , said the owners of Narva Power Gri… | neutral | neutral | CORRECT |
| 2 | SAMPO PLC Jarmo Salonen Head of Investor Relations and Group Communications tel. +358 10 516 0030 Di… | neutral | neutral | CORRECT |
| 3 | $TSLA yeah lets go down to 230s lol | negative | negative | CORRECT |

**Correct: 3 / 3.** Two of the three draws are neutral — the majority class — so this demo is a smoke test that the pipeline runs end to end, not evidence about the hard negative class, where recall is only 0.3136.

## 10. Future plan

1. **Fix the negative class:** class-weighted LinearSVC or a tuned decision threshold per class, and report the negative-recall trade-off explicitly; consider oversampling negative sentences.
2. **More labelled sentences:** the learning curve is still rising at 2,838 training sentences — more data is the cheapest win.
3. **Better text features:** character n-grams and domain lexicon features for ticker symbols and numbers ("$TSLA", "down to 230s"), which word TF-IDF handles poorly.
4. **A fairer market test:** intraday horizons and event windows instead of next-day close-to-close, ticker-fixed effects, and a proper time-based split (no shuffling across dates) before claiming any signal or lack of one.
5. **Transformer baseline:** a fine-tuned financial language model as a comparison point for the TF-IDF models, keeping the same split and the same market test so the comparison is fair.
6. **Calibration:** check whether the classifier's confidence scores are calibrated before using them as trading features at all.

## 11. References

- Financial PhraseBank — financial news sentences labelled negative, neutral and positive; shipped here as the local file `data_financial_phrasebank.csv` (5,842 rows).
- Market sentiment file — daily per-ticker sentiment aggregates (VADER compound, TextBlob polarity, FinBERT score and strengths, tweet counts) with daily and next-day returns; shipped here as the local file `data_market_sentiment_daily.csv` (4,720 ticker-days, 2021-10-27 to 2022-09-28).
- Scikit-learn — TfidfVectorizer, LogisticRegression, MultinomialNB, LinearSVC, StratifiedKFold cross-validation, learning curves, classification metrics.
- SciPy — Pearson and Spearman correlations.
- NumPy / pandas / Matplotlib — numerical work, data handling and figures.

## 12. Reproducibility

- **Notebook:** `50-financial-sentiment-market-github.ipynb` — 34 code cells, all executed with stored outputs (execution counts 1–34, 0 errors). Run top to bottom; it regenerates `results_summary.csv` from the two local files.
- **Files needed in the same folder:** `data_financial_phrasebank.csv` (5,842 rows, columns `Sentence` and `Sentiment`) and `data_market_sentiment_daily.csv` (4,720 rows, 12 columns). The notebook loads local files only — no download step and no external data path.
- **Environment:** Python 3.12.3; NumPy, pandas, Matplotlib, scikit-learn, SciPy. Random seeds are fixed (`random_state=42`) for the split, the models, cross-validation and the final demo draw, so a rerun gives the same numbers.
- **Split rule (exact):** sentences split 80/20 stratified, seed 42 — train 4,257, test 1,065 (118 negative / 576 neutral / 371 positive). Market ticker-days split 80/20 stratified, seed 42.
- **Expected outputs:** LinearSVC test accuracy 0.7446, macro F1 0.6431, macro ROC-AUC 0.8705; 3-fold CV mean 0.7599; train accuracy 0.9937 (gap +0.2491, disclosed); market direction accuracy 0.5244 vs majority baseline 0.5258; final demo 3/3 CORRECT.
- **Figures:** all figures in `figures/` are the notebook's own stored plot outputs, extracted unchanged.

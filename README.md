# Financial Sentiment Classification — and Whether It Predicts the Market

Classify financial sentences as negative, neutral or positive — then test whether the sentiment actually predicts next-day market direction. It classifies at 0.7446 accuracy, and it does not predict the market at all.

## Results

| Model | Test accuracy | Balanced accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC (macro, OvR) |
|---|---|---|---|---|---|---|
| **LinearSVC** | **0.7446** | 0.6264 | 0.6805 | 0.6264 | **0.6431** | 0.8705 |
| LogisticRegression | 0.7408 | 0.5718 | 0.7289 | 0.5718 | 0.5842 | 0.8761 |
| MultinomialNB | 0.6967 | 0.5059 | 0.7920 | 0.5059 | 0.4953 | — |
| Majority baseline (neutral) | 0.5408 | — | — | — | 0.2340 | — |

- Test set: **1,065 held-out sentences** (118 negative, 576 neutral, 371 positive).
- Best model by macro F1: **LinearSVC** — 3-fold CV accuracy **0.7599**, test accuracy 0.7446.
- Weak spot, stated plainly: negative recall is only **0.3136** — 37 of 118 negative sentences caught.
- Train accuracy is **0.9937** (gap +0.2491): the TF-IDF model memorises training sentences. CV ≈ test, so 0.7446 is the honest level on new sentences.
- Final live demo in the notebook: **3/3 CORRECT** on three held-out sentences drawn at random.
- **The market test is a negative result:** sentiment scores predict next-day direction at **0.5244**, below the majority baseline of 0.5258 (ROC-AUC 0.4808). Every sentiment–return correlation is within 0.02 of zero.

## Data

Two local files: `data_financial_phrasebank.csv` — 5,842 financial sentences labelled negative / neutral / positive (5,322 after removing 520 duplicate or empty sentences; neutral 53.58%, positive 31.70%, negative 14.72%) — and `data_market_sentiment_daily.csv` — 4,720 ticker-days across 25 tickers, 2021-10-27 to 2022-09-28, with daily VADER, TextBlob and FinBERT sentiment aggregates, tweet counts, daily returns and next-day returns. Both files have 0 missing values.

![Sentence length and next-day return distributions](figures/distributions.png)

![Monthly mean next-day return](figures/monthly-next-day-return.png)

![ROC curves, one-vs-rest, LinearSVC, test set](figures/roc-curves.png)

![Learning curve — LinearSVC](figures/learning-curve.png)

## Files

- `50-financial-sentiment-market-github.ipynb` — the full analysis, 34 code cells, executed with stored outputs (0 errors). Loads the two local CSV files, classifies the sentences, validates, then runs the market-direction test.
- `REPORT.md` — the complete report: gap, innovation, methodology, dataset, results, validation, prediction demo, future plan, references, and rerun notes.
- `figures/` — the notebook's own plot outputs: distributions, monthly returns, ROC curves, learning curve.

## Rerunning

Python 3.12.3 with NumPy, pandas, Matplotlib, scikit-learn and SciPy. Place the two data CSV files in the same folder as the notebook and run it top to bottom — it regenerates `results_summary.csv`. All random seeds are fixed (`random_state=42`), so a rerun gives the same numbers.

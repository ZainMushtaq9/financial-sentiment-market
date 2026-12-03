# Financial Sentiment and Market Behaviour
An ML notebook, with a full 30-cell EDA, that classifies financial-news
sentiment and then tests, honestly, whether daily sentiment scores move
with next-day market returns. The classifier works; the market link does
not — and the report says so plainly.
Training and results are identical to the checked baseline (same
phrasebank file, same TF-IDF + LogisticRegression, same 80/20 stratified
split with seed 42). Only the variable names were renamed consistently
throughout the notebook, and 30 EDA cells (EDA 1–30) were added. No new
models were added and nothing in the training pipeline was changed.
- **Dataset:** Financial phrasebank — 5,842 news sentences labelled positive / neutral / negative; plus a dated market panel of 4,720 ticker-days (25 tickers, 2021-10-27 to 2022-09-28) with daily sentiment-score means and next-day returns
- **Notebook:** `financial-sentiment-market.ipynb` (40 code cells, 0 markdown cells, executed, no errors)
- **Full report:** `REPORT.md`
## Results (verified, test sentences n=1169, seed 42)
| Model | Accuracy | Balanced accuracy | F1 (macro) | ROC-AUC (macro OvR) |
|---|---|---|---|---|
| LogisticRegression (TF-IDF) | **0.7100** | 0.5637 | 0.5647 | 0.8472 |
| MultinomialNB (TF-IDF) | **0.7134** | 0.5579 | 0.5577 | — |
| Majority-class baseline | 0.5355 | 0.3333 | 0.2325 | — |
Per class (LogisticRegression): negative: precision/recall/F1 0.30/0.12/0.17; neutral: 0.72/0.89/0.79; positive: 0.78/0.68/0.73. Confusion matrix (test, n=1169): [[21, 109, 42], [39, 557, 30], [9, 110, 252]].
3-fold CV (LogisticRegression, training sentences): mean **0.7010**, std 0.0020; fold scores 0.7015, 0.6983, 0.7033.
**Market link (verified, n=4720 ticker-days) — the headline claim does NOT hold:** Pearson correlation of daily sentiment score with next-day return is FinBERT 0.0162 (p=0.266), VADER 0.0001 (p=0.995), TextBlob 0.0032 (p=0.824) — all within 0.02 of zero. A next-day direction model built on same-day sentiment scores 0.5508 accuracy on a chronological test (n=944) against a 0.5530 majority baseline — it does not beat guessing the majority direction. Sentiment classifies text; it does not predict this market panel — see `REPORT.md` §5 and §8.
## Graphs
![Sentiment balance](outputs/figures/eda05_target_balance.png)
![Common words](outputs/figures/eda10_common_words.png)
![Confusion matrix](outputs/figures/confusion_matrix.png)
![Feature importance](outputs/figures/feature_importance.png)
![ROC curve](outputs/figures/roc_curve.png)
![Sentiment-return correlation](outputs/figures/sentiment_return_correlation.png)
![Learning curve](outputs/figures/learning_curve.png)
## What's inside
- `financial-sentiment-market.ipynb` — clean notebook: 40 code cells only (0 markdown cells), 30 EDA code cells (EDA 1–EDA 30),
TF-IDF sentiment classification, validation (CV, confusion matrix, ROC, classification report, learning curve), market-link tests
- `data/financial_phrasebank.csv` — dataset (5,842 sentences)
- `data/market_sentiment_daily.csv` — dated panel (4,720 ticker-days, 12 columns)
- `outputs/figures/` — 21 PNG charts
- `outputs/tables/` — 20 CSV tables (model comparison, CV, classification report, sentiment-return correlations, …)
## How to run
```bash
cd 50-financial-sentiment-market
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
financial-sentiment-market.ipynb \
--output financial-sentiment-market.ipynb \
--ExecutePreprocessor.timeout=1200
```
Runs in a few minutes and regenerates `outputs/figures/` and `outputs/tables/`.

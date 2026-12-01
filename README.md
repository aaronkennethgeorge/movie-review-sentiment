# Movie Review Sentiment

A small, dependency-free machine learning demo that classifies movie reviews as positive or negative with a multinomial Naive Bayes model.

## Run it

Requires Python 3.10 or newer. No packages to install.

```bash
python sentiment.py --evaluate
python sentiment.py --text "The story was charming and the cast was wonderful."
```

Run the script without arguments to see the holdout evaluation. The model uses a fixed 20% holdout from each label so the result is repeatable. It then trains on the full sample corpus when you pass `--text`. If a review shares no words with the sample corpus, the script says so instead of guessing a label from the class priors alone.

## How it works

The model tokenizes each review, counts words for each label, and applies Laplace smoothing so unseen words do not make a probability zero. It combines those word likelihoods with class priors and converts the log scores to a normalized confidence estimate.

The included 48-review dataset is a tiny hand-written teaching sample, not a representative movie-review benchmark. The confidence is the model's estimate for this dataset, not a guarantee of correctness. For real use, replace the CSV with a larger, representative, properly licensed dataset and evaluate it on data the model never saw.

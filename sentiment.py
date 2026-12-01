"""A small, dependency-free movie review sentiment classifier."""

from __future__ import annotations

import argparse
import csv
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path


DATA_PATH = Path(__file__).with_name("reviews.csv")
TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")


def tokenize(text: str) -> list[str]:
    """Lowercase a review and return word tokens, keeping contractions."""
    return TOKEN_RE.findall(text.lower())


def load_reviews(path: Path = DATA_PATH) -> list[tuple[str, str]]:
    with path.open(encoding="utf-8", newline="") as csv_file:
        rows = list(csv.DictReader(csv_file))
    reviews = [(row["text"].strip(), row["label"].strip()) for row in rows]
    if not reviews or any(label not in {"positive", "negative"} for _, label in reviews):
        raise ValueError("The dataset must contain positive and negative labels.")
    return reviews


class NaiveBayesSentiment:
    """Multinomial Naive Bayes with Laplace smoothing."""

    def __init__(self, alpha: float = 1.0) -> None:
        if alpha <= 0:
            raise ValueError("alpha must be greater than zero")
        self.alpha = alpha
        self.labels: list[str] = []
        self.document_counts: Counter[str] = Counter()
        self.word_counts: dict[str, Counter[str]] = defaultdict(Counter)
        self.total_words: Counter[str] = Counter()
        self.vocabulary: set[str] = set()
        self.total_documents = 0

    def fit(self, reviews: list[tuple[str, str]]) -> NaiveBayesSentiment:
        self.labels = sorted({label for _, label in reviews})
        self.document_counts.clear()
        self.word_counts.clear()
        self.total_words.clear()
        self.vocabulary.clear()
        self.total_documents = len(reviews)

        for text, label in reviews:
            tokens = tokenize(text)
            self.document_counts[label] += 1
            self.word_counts[label].update(tokens)
            self.total_words[label] += len(tokens)
            self.vocabulary.update(tokens)
        return self

    def predict_scores(self, text: str) -> dict[str, float]:
        if not self.labels or not self.vocabulary:
            raise ValueError("Fit the model before making predictions.")

        tokens = [token for token in tokenize(text) if token in self.vocabulary]
        if not tokens:
            raise ValueError("none of those words appear in the training reviews")

        vocabulary_size = len(self.vocabulary)
        scores: dict[str, float] = {}
        for label in self.labels:
            score = math.log(self.document_counts[label] / self.total_documents)
            denominator = self.total_words[label] + self.alpha * vocabulary_size
            for token in tokens:
                count = self.word_counts[label][token]
                score += math.log((count + self.alpha) / denominator)
            scores[label] = score
        return scores

    def predict(self, text: str) -> tuple[str, float]:
        scores = self.predict_scores(text)
        label = max(scores, key=scores.get)
        largest = max(scores.values())
        weights = {key: math.exp(value - largest) for key, value in scores.items()}
        confidence = weights[label] / sum(weights.values())
        return label, confidence


def split_by_label(
    reviews: list[tuple[str, str]], test_fraction: float = 0.2, seed: int = 13
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Shuffle each label with a fixed seed, then hold out its last slice.

    Shuffling matters: the dataset is grouped by theme, so taking the tail
    without shuffling would test on vocabulary the model never saw.
    """
    groups: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for review in reviews:
        groups[review[1]].append(review)

    training: list[tuple[str, str]] = []
    testing: list[tuple[str, str]] = []
    for group in groups.values():
        shuffled = list(group)
        random.Random(seed).shuffle(shuffled)
        test_count = max(1, round(len(shuffled) * test_fraction))
        if len(shuffled) <= test_count:
            raise ValueError("Each label needs more examples than the test set size.")
        training.extend(shuffled[:-test_count])
        testing.extend(shuffled[-test_count:])
    return training, testing


def evaluate(reviews: list[tuple[str, str]]) -> float:
    training, testing = split_by_label(reviews)
    model = NaiveBayesSentiment().fit(training)
    correct = 0
    for text, label in testing:
        try:
            predicted, _ = model.predict(text)
        except ValueError:
            continue  # no words in common with the training set counts as a miss
        correct += predicted == label
    accuracy = correct / len(testing)
    print(f"Holdout accuracy: {correct}/{len(testing)} ({accuracy:.0%})")
    print(f"Training reviews: {len(training)} | Test reviews: {len(testing)}")
    return accuracy


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify a movie review's sentiment.")
    parser.add_argument("--text", help="review text to classify")
    parser.add_argument("--evaluate", action="store_true", help="evaluate on a holdout set")
    args = parser.parse_args()

    reviews = load_reviews()
    if args.evaluate or args.text is None:
        evaluate(reviews)
    if args.text is not None:
        model = NaiveBayesSentiment().fit(reviews)
        try:
            label, confidence = model.predict(args.text)
        except ValueError as error:
            print(f"Cannot classify that review: {error}.")
            return
        print(f"Prediction: {label} ({confidence:.0%} model confidence)")


if __name__ == "__main__":
    main()

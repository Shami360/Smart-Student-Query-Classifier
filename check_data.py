"""Checks the datasets: counts, exact duplicates and near-duplicates.

Run:  python check_data.py
"""
import re

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import (CATEGORIES, TEST_CSV, TRAIN_CSV, TRAIN_UNRELATED_CSV,
                        VALIDATION_CSV)
from src.preprocess import clean_text

SIMILARITY_LIMIT = 0.80     # 1.0 means the same text


def one_word_apart(a, b):
    """True if two questions of 5+ words differ by swapping only one word."""
    a, b = a.split(), b.split()
    if len(a) != len(b) or len(a) < 5:
        return False
    return sum(x != y for x, y in zip(a, b)) <= 1


def main():
    files = {"train": TRAIN_CSV, "train_unrelated": TRAIN_UNRELATED_CSV,
             "validation": VALIDATION_CSV, "test": TEST_CSV}
    data = pd.concat(
        [pd.read_csv(path).assign(file=name) for name, path in files.items()],
        ignore_index=True)
    data["clean"] = data["question"].map(clean_text)

    print(pd.crosstab(data["category"], data["file"]).to_string(), "\n")

    train = data[data["file"] == "train"]
    ok = True
    if train["category"].value_counts().reindex(CATEGORIES).min() < 150:
        print("PROBLEM: a category has fewer than 150 training questions")
        ok = False

    duplicates = data[data.duplicated("clean", keep=False)]
    if len(duplicates):
        print("PROBLEM: exact duplicates\n", duplicates.to_string())
        ok = False

    # Compare every question with every other question.
    vectors = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5)).fit_transform(data["clean"])
    similarity = (vectors @ vectors.T).toarray()
    for i in range(len(data)):
        for j in range(i + 1, len(data)):
            swap = one_word_apart(data["clean"][i], data["clean"][j])
            if similarity[i, j] >= SIMILARITY_LIMIT or swap:
                print(f"PROBLEM: near-duplicate {similarity[i, j]:.2f} "
                      f"[{data['file'][i]}] {data['question'][i]!r}  <->  "
                      f"[{data['file'][j]}] {data['question'][j]!r}")
                ok = False
    print("Data check passed." if ok else "Data check FAILED.")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)

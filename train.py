"""Trains and compares the models, picks the best one, chooses the confidence
threshold on the validation set, and saves the final model.

Run:  python train.py
The test set is NOT used in this file. See evaluate.py for the final test.
"""
import json
import platform

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold,
                                     StratifiedKFold, cross_validate)

from src import charts
from src.config import (MODEL_FILE, OTHER_LABEL, RANDOM_SEED, RESULTS_DIR,
                        TRAIN_CSV, TRAIN_UNRELATED_CSV, VALIDATION_CSV)
from src.pipeline import PARAMETER_GRIDS, add_probabilities, build_model

SCORES = {
    "accuracy": "accuracy",
    "precision": "precision_macro",
    "recall": "recall_macro",
    "f1": "f1_macro",
}

# The Roman Urdu question words are added so that the "remove stop words"
# test treats both languages in the same way.
ROMAN_URDU_STOP_WORDS = {
    "kab", "kya", "kia", "kaise", "kahan", "kitni", "kitna", "kitne", "kis",
    "hai", "hain", "ho", "ka", "ki", "ke", "ko", "se", "mein", "par", "hoga",
    "mera", "meri", "mujhe", "aur", "ya", "nahi", "karna", "karun",
}


def compare_models(questions, labels):
    """Tune each model, then score it with repeated cross-validation."""
    print("STEP 1  Comparing models with cross-validation on the training data")
    tuning_folds = StratifiedKFold(5, shuffle=True, random_state=RANDOM_SEED)
    # Different random folds are used for scoring than for tuning.
    scoring_folds = RepeatedStratifiedKFold(
        n_splits=5, n_repeats=3, random_state=RANDOM_SEED + 1)

    rows = []
    for name, grid in PARAMETER_GRIDS.items():
        search = GridSearchCV(build_model(name), grid, scoring="f1_macro",
                              cv=tuning_folds, n_jobs=-1)
        search.fit(questions, labels)
        scores = cross_validate(search.best_estimator_, questions, labels,
                                scoring=SCORES, cv=scoring_folds, n_jobs=-1)
        row = {"model": name, "best_setting": search.best_params_}
        for metric in SCORES:
            row[metric] = scores[f"test_{metric}"].mean()
            row[f"{metric}_std"] = scores[f"test_{metric}"].std()
        rows.append(row)
        print(f"  {name:<20} F1 {row['f1']:.3f} (+/- {row['f1_std']:.3f})  "
              f"accuracy {row['accuracy']:.3f}  {search.best_params_}")
    return rows


def test_feature_choices(name, params, questions, labels):
    """Check the effect of each text-processing choice on the best model."""
    print("STEP 2  Checking text-processing choices")
    choices = {
        "Words + characters (used)": {},
        "Words only": {"use_chars": False},
        "Characters only": {"use_words": False},
        "Words + characters, stop words removed": {
            "remove_stop_words": True},
    }
    stop_words = ENGLISH_STOP_WORDS | ROMAN_URDU_STOP_WORDS
    folds = RepeatedStratifiedKFold(
        n_splits=5, n_repeats=3, random_state=RANDOM_SEED + 1)

    rows = []
    for label, options in choices.items():
        options = dict(options)
        texts = questions
        if options.pop("remove_stop_words", False):
            # Remove them from the text itself, so that the character
            # features cannot see them either.
            texts = questions.map(lambda q: " ".join(
                w for w in q.lower().split()
                if w.strip("?.,!'") not in stop_words))
        model = build_model(name, **options).set_params(**params)
        scores = cross_validate(model, texts, labels, scoring=SCORES,
                                cv=folds, n_jobs=-1)
        rows.append({"features": label, "f1": scores["test_f1"].mean(),
                     "f1_std": scores["test_f1"].std(),
                     "accuracy": scores["test_accuracy"].mean()})
        print(f"  {label:<42} F1 {rows[-1]['f1']:.3f}")
    return rows


def choose_threshold(model, validation):
    """Pick the confidence threshold using validation.csv only.

    Too low  -> unrelated questions get a wrong category.
    Too high -> good questions are answered with "Not sure".
    We pick the value with the best average of the two success rates.
    """
    print("STEP 3  Choosing the confidence threshold on validation.csv")
    probabilities = model.predict_proba(validation["question"])
    # Keep only the six real categories (same rule as src/predictor.py).
    real = model.classes_ != OTHER_LABEL
    probabilities, classes = probabilities[:, real], model.classes_[real]
    confidence = probabilities.max(axis=1)
    guess = classes[probabilities.argmax(axis=1)]
    unrelated = (validation["category"] == OTHER_LABEL).to_numpy()
    correct = guess == validation["category"].to_numpy()

    rows = []
    for threshold in np.round(np.arange(0.10, 0.951, 0.01), 2):
        accepted = confidence >= threshold
        answered = (accepted & correct)[~unrelated].mean()
        rejected = (~accepted)[unrelated].mean()
        rows.append({"threshold": float(threshold),
                     "student_questions_correct": answered,
                     "unrelated_rejected": rejected,
                     "balanced_score": (answered + rejected) / 2})
    table = pd.DataFrame(rows)
    best = table.loc[table["balanced_score"].idxmax()]
    print(f"  threshold {best['threshold']:.2f}: "
          f"{best['student_questions_correct']:.1%} of student questions "
          f"correct, {best['unrelated_rejected']:.1%} of unrelated rejected")
    return table, best.to_dict()


def main():
    # The unrelated questions teach the model what "Other" looks like.
    train = pd.concat([pd.read_csv(TRAIN_CSV),
                       pd.read_csv(TRAIN_UNRELATED_CSV)], ignore_index=True)
    validation = pd.read_csv(VALIDATION_CSV)
    questions, labels = train["question"], train["category"]
    print(f"Training questions: {len(train)}\n")

    comparison = compare_models(questions, labels)
    best = max(comparison, key=lambda row: row["f1"])
    name, params = best["model"], best["best_setting"]
    print(f"  Best model: {name}\n")

    features = test_feature_choices(name, params, questions, labels)
    print()

    # Train the winner on all training questions.
    model = add_probabilities(name, build_model(name).set_params(**params))
    model.fit(questions, labels)

    threshold_table, chosen = choose_threshold(model, validation)

    MODEL_FILE.parent.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": model, "threshold": chosen["threshold"],
                 "model_name": name}, MODEL_FILE, compress=3)

    summary = {
        "training_questions": len(train),
        "validation_questions": len(validation),
        "model_comparison": comparison,
        "best_model": name,
        "best_setting": params,
        "feature_choices": features,
        "threshold": chosen,
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
    }
    (RESULTS_DIR / "training_results.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame(comparison).to_csv(
        RESULTS_DIR / "model_comparison.csv", index=False)
    threshold_table.to_csv(RESULTS_DIR / "threshold_search.csv", index=False)
    charts.model_comparison(comparison, RESULTS_DIR / "model_comparison.png")
    charts.threshold_search(threshold_table, chosen["threshold"],
                            RESULTS_DIR / "threshold_search.png")
    print(f"\nModel saved to {MODEL_FILE}")
    print("Now run:  python evaluate.py")


if __name__ == "__main__":
    main()

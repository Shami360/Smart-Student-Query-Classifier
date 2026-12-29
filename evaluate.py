"""Final test of the saved model on test.csv, which was never used in training
or in choosing the threshold.

Run:  python evaluate.py
"""
import json

import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix)

from src import charts
from src.config import (CATEGORIES, OTHER_DISPLAY, OTHER_LABEL, RESULTS_DIR,
                        TEST_CSV)
from src.predictor import QueryClassifier


def main():
    classifier = QueryClassifier()
    test = pd.read_csv(TEST_CSV)

    answers = [classifier.predict(q) for q in test["question"]]
    test["predicted"] = [
        OTHER_LABEL if a["category"] == OTHER_DISPLAY else a["category"]
        for a in answers]
    test["best_guess"] = [a["best_guess"] for a in answers]
    test["confidence"] = [round(a["confidence"], 3) for a in answers]

    # A) The complete system: six categories plus "Other / Not sure".
    names = CATEGORIES + [OTHER_LABEL]
    report = classification_report(test["category"], test["predicted"],
                                   labels=names, output_dict=True,
                                   zero_division=0)
    accuracy = accuracy_score(test["category"], test["predicted"])
    matrix = confusion_matrix(test["category"], test["predicted"],
                              labels=names)

    # B) The classifier alone: student questions only, no threshold.
    student = test[test["category"] != OTHER_LABEL]
    unrelated = test[test["category"] == OTHER_LABEL]
    plain_report = classification_report(
        student["category"], student["best_guess"], labels=CATEGORIES,
        output_dict=True, zero_division=0)
    plain_accuracy = accuracy_score(student["category"], student["best_guess"])

    answered = student[student["predicted"] != OTHER_LABEL]
    summary = {
        "model": classifier.model_name,
        "threshold": classifier.threshold,
        "test_questions": len(test),
        "student_questions": len(student),
        "unrelated_questions": len(unrelated),
        "full_system": {"accuracy": accuracy, "report": report,
                        "labels": names,
                        "confusion_matrix": matrix.tolist()},
        "without_threshold": {"accuracy": plain_accuracy,
                              "report": plain_report},
        "behaviour": {
            "student_correct": int(
                (student["predicted"] == student["category"]).sum()),
            "student_not_sure": int(
                (student["predicted"] == OTHER_LABEL).sum()),
            "student_wrong_category": int(
                (answered["predicted"] != answered["category"]).sum()),
            "unrelated_rejected": int(
                (unrelated["predicted"] == OTHER_LABEL).sum()),
        },
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "test_results.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    test.to_csv(RESULTS_DIR / "test_predictions.csv", index=False)
    charts.confusion(matrix, names, RESULTS_DIR / "confusion_matrix.png")

    print(f"Model: {classifier.model_name}, "
          f"threshold {classifier.threshold:.2f}\n")
    print("A) COMPLETE SYSTEM (six categories + Other)")
    print(classification_report(test["category"], test["predicted"],
                                labels=names, zero_division=0, digits=3))
    print("Confusion matrix (rows = true, columns = predicted)")
    print(pd.DataFrame(matrix, index=names, columns=names).to_string(), "\n")
    print("B) CLASSIFIER ALONE (student questions, no threshold)")
    print(f"accuracy {plain_accuracy:.3f}, "
          f"macro F1 {plain_report['macro avg']['f1-score']:.3f}\n")
    print("Behaviour:", summary["behaviour"])


if __name__ == "__main__":
    main()

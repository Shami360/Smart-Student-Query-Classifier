"""Classify questions in the terminal, without the web app.

Run:  python predict.py "When will my final exams start?"
 or:  python predict.py          (then type questions one by one)
"""
import sys

from src.predictor import QueryClassifier


def show(classifier, question):
    result = classifier.predict(question)
    print(f"  -> {result['category']}  "
          f"(confidence {result['confidence']:.0%}, "
          f"closest: {result['best_guess']})")


def main():
    classifier = QueryClassifier()
    if len(sys.argv) > 1:
        show(classifier, " ".join(sys.argv[1:]))
        return
    print("Type a question, or press Enter on an empty line to stop.")
    while question := input("Question: ").strip():
        show(classifier, question)


if __name__ == "__main__":
    main()

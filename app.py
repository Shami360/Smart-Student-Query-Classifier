"""Streamlit web app.

Run:  streamlit run app.py
"""
import streamlit as st

from src.config import OTHER_DISPLAY
from src.predictor import QueryClassifier

EXAMPLES = [
    "When will my final exams start?",
    "meri fees kab jama karni hai",
    "How do I apply for the BS program?",
    "My attendance is 70%, can I sit in the exam?",
    "Which room is my next class in?",
    "schlorship ke liye kaise apply karun",
    "How do I cook biryani?",
]

# What each category covers, shown under the answer.
ABOUT = {
    "Admission": "Applying, eligibility, entry tests and merit lists.",
    "Examination": "Papers, date sheets, results, grades and transcripts.",
    "Fees": "Payments, challans, dues, fines and refunds.",
    "Attendance": "Attendance percentage, leave and absences.",
    "Timetable": "Class times, rooms, holidays and schedules.",
    "Scholarships": "Scholarships, stipends, loans and financial aid.",
}
ICONS = {
    "Admission": ":material/school:",
    "Examination": ":material/edit_note:",
    "Fees": ":material/payments:",
    "Attendance": ":material/how_to_reg:",
    "Timetable": ":material/calendar_month:",
    "Scholarships": ":material/workspace_premium:",
}


@st.cache_resource
def load_classifier():
    """Load the model once and keep it in memory."""
    return QueryClassifier()


def use_example(text):
    st.session_state["question"] = text


def show_answer(result):
    with st.container(border=True):
        if result["category"] == OTHER_DISPLAY:
            st.subheader(f":material/help: {OTHER_DISPLAY}")
            if result["best_guess"] is None:
                st.write("Please type a question in words.")
                return
            st.write("The question looks unrelated to the six categories, or "
                     "the system is not confident enough to answer.")
            st.caption(f"Closest category: {result['best_guess']} "
                       f"({result['confidence']:.0%} confidence)")
        else:
            category = result["category"]
            st.subheader(f"{ICONS[category]} {category}")
            st.write(ABOUT[category])
            st.progress(result["confidence"],
                        text=f"Confidence: {result['confidence']:.0%}")

    with st.expander("See the score of every category"):
        ranked = sorted(result["scores"].items(), key=lambda x: -x[1])
        for category, score in ranked:
            st.progress(score, text=f"{category}: {score:.0%}")
        rest = 1 - sum(result["scores"].values())
        st.caption(f"Remaining {max(rest, 0):.0%}: the question looks "
                   "unrelated to all six categories.")


def main():
    st.set_page_config(page_title="Student Query Classifier",
                       page_icon=":material/forum:")
    st.title("Smart Student Query Classification")
    st.write("Type a university question in English or Roman Urdu. The system "
             "will tell you which category it belongs to.")

    try:
        classifier = load_classifier()
    except FileNotFoundError:
        st.error("The model file is missing. Run `python train.py` first.")
        st.stop()

    question = st.text_input(
        "Your question", key="question", max_chars=300,
        placeholder="For example: When will my final exams start?")
    st.button("Find category", type="primary")

    if question.strip():
        show_answer(classifier.predict(question))

    st.markdown("**Try an example**")
    with st.container(horizontal=True):
        for example in EXAMPLES:
            st.button(example, on_click=use_example, args=(example,))

    st.divider()
    st.caption(f"Model: {classifier.model_name} with TF-IDF features. Answers "
               f"below {classifier.threshold:.0%} confidence are shown as "
               f"“{OTHER_DISPLAY}”. Trained on a synthetic dataset, so it "
               "can make mistakes.")


main()

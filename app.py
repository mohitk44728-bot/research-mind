from flask import Flask, render_template, request
from pypdf import PdfReader
import os
import re
from collections import Counter

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


STOP_WORDS = {
    "this", "that", "with", "from", "which", "were", "their",
    "have", "been", "these", "they", "also", "into", "using",
    "such", "than", "then", "there", "about", "more", "some",
    "other", "study", "research", "results", "result", "method",
    "methods", "paper", "based", "between", "through", "while",
    "where", "when", "what", "will", "would", "could", "should",
    "each", "used", "use", "data", "according", "shown"
}


def analyze_document(text):

    text = re.sub(r"\s+", " ", text).strip()

    sentences = re.split(r"(?<=[.!?])\s+", text)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 20]

    # Summary
    summary = " ".join(sentences[:7])

    # Main Points
    main_keywords = [
        "important", "objective", "purpose", "study",
        "research", "method", "approach", "analysis",
        "result", "finding", "conclusion"
    ]

    main_points = []

    for sentence in sentences:
        if any(word in sentence.lower() for word in main_keywords):
            main_points.append(sentence)

    if len(main_points) < 5:
        main_points = sentences[:8]

    main_points = list(dict.fromkeys(main_points))[:8]

    # Important Topics
    words = re.findall(r"\b[a-zA-Z]{4,}\b", text.lower())

    useful_words = [
        word for word in words
        if word not in STOP_WORDS
    ]

    frequency = Counter(useful_words)

    important_topics = [
        word.title()
        for word, count in frequency.most_common(12)
    ]

    # Key Findings
    finding_keywords = [
        "found", "finding", "result", "significant",
        "showed", "demonstrated", "indicated",
        "revealed", "improved", "increase",
        "decrease", "effective", "accuracy"
    ]

    key_findings = []

    for sentence in sentences:
        if any(word in sentence.lower() for word in finding_keywords):
            key_findings.append(sentence)

    key_findings = list(dict.fromkeys(key_findings))[:8]

    if not key_findings:
        key_findings = [
            "No specific key findings were automatically detected."
        ]

    # Conclusion
    conclusion = [
        s for s in sentences
        if "conclusion" in s.lower()
    ]

    if conclusion:
        conclusion = " ".join(conclusion[:3])
    else:
        conclusion = "No specific conclusion section was detected."

    # Important Study Topics
    study_keywords = [
        "theory", "concept", "model", "framework",
        "technique", "system", "process", "application",
        "technology", "algorithm", "development",
        "analysis", "treatment", "classification"
    ]

    study_topics = []

    for sentence in sentences:
        if any(word in sentence.lower() for word in study_keywords):
            study_topics.append(sentence)

    study_topics = list(dict.fromkeys(study_topics))[:6]

    # Keywords
    keywords = [
        word.title()
        for word, count in frequency.most_common(15)
    ]

    # Important Questions
    questions = []

    for topic in important_topics[:6]:
        questions.append(
            f"What is the role of {topic} in this document?"
        )

    for topic in important_topics[6:10]:
        questions.append(
            f"Explain the importance of {topic}."
        )

    return {
        "summary": summary,
        "main_points": main_points,
        "important_topics": important_topics,
        "key_findings": key_findings,
        "conclusion": conclusion,
        "study_topics": study_topics,
        "keywords": keywords,
        "questions": questions,
        "word_count": len(text.split()),
        "page_count": len(reader.pages) if "reader" in globals() else 0
    }


@app.route("/", methods=["GET", "POST"])
def home():

    if request.method == "POST":

        file = request.files.get("document")

        if not file or file.filename == "":
            return "Please select a PDF document."

        if not file.filename.lower().endswith(".pdf"):
            return "Only PDF files are supported."

        file_path = os.path.join(
            app.config["UPLOAD_FOLDER"],
            file.filename
        )

        file.save(file_path)

        reader = PdfReader(file_path)

        text = ""

        for page in reader.pages:
            text += page.extract_text() or ""

        analysis = analyze_document(text)

        analysis["page_count"] = len(reader.pages)

        return render_template(
            "result.html",
            analysis=analysis
        )

    return render_template("index.html")


if __name__ == "__main__":
    app.run(debug=True)
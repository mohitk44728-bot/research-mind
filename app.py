
from flask import Flask, render_template, request, session, redirect, url_for, flash
from pypdf import PdfReader
from google import genai
from dotenv import load_dotenv
from werkzeug.utils import secure_filename
from collections import Counter
from pathlib import Path
import os
import re
import uuid
import json

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

app = Flask(__name__)

app.secret_key = os.getenv(
    "FLASK_SECRET_KEY",
    "change-this-local-secret-before-deployment"
)

app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024

UPLOAD_FOLDER = BASE_DIR / "uploads"
UPLOAD_FOLDER.mkdir(exist_ok=True)

MODEL_NAME = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.5-flash-lite"
)

DOCUMENTS = {}

STOP_WORDS = set(
    "this that with from which were their have been these they also into using such than then there about more some other study research results result method methods paper based between through while where when what will would could should each used use data according shown document documents important information provide provides analysis".split()
)


# --------------------------------------------------
# GEMINI CLIENT
# --------------------------------------------------

_gemini_client = None


def get_client():

    global _gemini_client

    key = os.getenv("GEMINI_API_KEY")

    if not key:
        raise RuntimeError(
            "GEMINI_API_KEY is missing. Add it to the .env file."
        )

    if _gemini_client is None:
        _gemini_client = genai.Client(api_key=key)

    return _gemini_client


def ask_gemini(prompt, text, max_chars=85000):

    clipped = text[:max_chars]

    client = get_client()

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=(
            f"{prompt}\n\n"
            f"DOCUMENT TEXT:\n{clipped}"
        ),
    )

    answer = (response.text or "").strip()

    if not answer:
        raise RuntimeError(
            "The AI returned an empty response. Please try again."
        )

    return answer


# --------------------------------------------------
# LOCAL DOCUMENT ANALYSIS (FALLBACK)
# --------------------------------------------------

def local_insights(text):

    clean = re.sub(r"\s+", " ", text).strip()

    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+", clean)
        if len(s.strip()) > 35
    ]

    words = re.findall(
        r"\b[a-zA-Z]{4,}\b",
        clean.lower()
    )

    topics = [
        w.title()
        for w, _ in Counter(
            w for w in words if w not in STOP_WORDS
        ).most_common(10)
    ]

    return {
        "summary": (
            " ".join(sentences[:5])
            if sentences
            else "No readable text was found in this PDF."
        ),

        "main_points": sentences[:7],

        "important_topics": topics,

        "key_findings": [
            s for s in sentences
            if any(
                k in s.lower()
                for k in [
                    "found",
                    "finding",
                    "result",
                    "significant",
                    "showed",
                    "demonstrated",
                    "revealed"
                ]
            )
        ][:6],

        "conclusion": next(
            (
                s for s in sentences
                if "conclusion" in s.lower()
            ),
            "No clearly labelled conclusion was detected."
        ),

        "questions": [
            f"Explain {topic} in the context of this document."
            for topic in topics[:5]
        ],
    }


# --------------------------------------------------
# AI DOCUMENT ANALYSIS
# --------------------------------------------------

def generate_document_analysis(text):

    prompt = """
You are ResearchMind, an expert academic PDF analyst.

Read and understand the supplied document carefully.
Generate all six sections using ONLY information supported
by the document.

Return ONLY valid JSON. Do not use Markdown code fences.

Use exactly this JSON structure:

{
  "summary": "A clear and useful summary in simple English.",
  "main_points": [
    "Important point 1",
    "Important point 2"
  ],
  "important_topics": [
    "Actual topic 1",
    "Actual topic 2"
  ],
  "key_findings": [
    "Important finding 1",
    "Important finding 2"
  ],
  "conclusion": "Overall conclusion of the document.",
  "questions": [
    "Study question 1",
    "Study question 2"
  ]
}

DETAILED INSTRUCTIONS:

1. SUMMARY:
Write a meaningful academic summary explaining the
document's purpose, subject, important concepts and
overall content. Use simple English.

2. MAIN POINTS:
Extract 5 to 8 important points from the document.
Avoid repeating the same information.

3. IMPORTANT TOPICS:
Identify 5 to 10 actual subjects, chapters or concepts
discussed in the document.
Do not generate unrelated topics.

4. KEY FINDINGS:
Extract important findings, results, observations or
conclusions that are actually supported by the document.
If it is a theoretical document without research findings,
mention its important academic takeaways instead.
Do not invent experimental results.

5. CONCLUSION:
Explain the overall conclusion in simple words.
If no explicit conclusion exists, provide a reasonable
content-based inference and do not pretend it is quoted.

6. STUDY QUESTIONS:
Generate 5 to 8 useful questions based on the document.
Include conceptual and exam-oriented questions.

GENERAL RULES:
- Use simple, natural English.
- Do not add outside information.
- Do not invent facts, statistics or experiments.
- Keep every section relevant to the uploaded PDF.
- Return valid JSON only.
"""

    raw = ask_gemini(
        prompt,
        text,
        max_chars=85000
    )

    # Remove possible Markdown code fences
    raw = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        raw.strip(),
        flags=re.IGNORECASE
    )

    # Extract JSON if extra text is returned
    start = raw.find("{")
    end = raw.rfind("}")

    if start == -1 or end == -1:
        raise ValueError(
            "Gemini did not return valid JSON."
        )

    data = json.loads(raw[start:end + 1])

    fallback = local_insights(text)

    def clean_list(value, fallback_value):

        if not isinstance(value, list):
            return fallback_value

        result = [
            str(item).strip()
            for item in value
            if item and str(item).strip()
        ]

        return result if result else fallback_value

    summary = data.get("summary")

    if not isinstance(summary, str) or not summary.strip():
        summary = fallback["summary"]

    conclusion = data.get("conclusion")

    if not isinstance(conclusion, str) or not conclusion.strip():
        conclusion = fallback["conclusion"]

    return {
        "summary": summary.strip(),

        "main_points": clean_list(
            data.get("main_points"),
            fallback["main_points"]
        ),

        "important_topics": clean_list(
            data.get("important_topics"),
            fallback["important_topics"]
        ),

        "key_findings": clean_list(
            data.get("key_findings"),
            fallback["key_findings"]
        ),

        "conclusion": conclusion.strip(),

        "questions": clean_list(
            data.get("questions"),
            fallback["questions"]
        ),
    }


# --------------------------------------------------
# ERROR HANDLING
# --------------------------------------------------

@app.errorhandler(413)
def too_large(_error):

    return (
        "PDF is too large. Please upload a file smaller than 25 MB.",
        413
    )


# --------------------------------------------------
# HOME AND PDF UPLOAD
# --------------------------------------------------

@app.route("/", methods=["GET", "POST"])
def home():

    if request.method == "POST":

        file = request.files.get("document")

        if not file or not file.filename:
            flash("Please choose a PDF file.", "error")
            return redirect(url_for("home"))

        filename = secure_filename(file.filename)

        if not filename.lower().endswith(".pdf"):
            flash("Only PDF files are supported.", "error")
            return redirect(url_for("home"))

        stored_name = f"{uuid.uuid4().hex}_{filename}"
        path = UPLOAD_FOLDER / stored_name

        file.save(path)

        try:

            reader = PdfReader(str(path))

            if reader.is_encrypted:
                raise ValueError(
                    "This PDF is password protected. "
                    "Please upload an unlocked PDF."
                )

            page_text = [
                page.extract_text() or ""
                for page in reader.pages
            ]

            full_text = "\n".join(page_text).strip()

            if not full_text:
                raise ValueError(
                    "No selectable text was found. "
                    "This may be a scanned PDF."
                )

            # Local fallback analysis
            insights = local_insights(full_text)

            ai_status = "AI analysis generated successfully"

            # Generate all six sections using Gemini
            try:

                insights = generate_document_analysis(full_text)

            except Exception as ai_error:

                ai_status = (
                    "AI unavailable; showing local analysis. "
                    f"Details: {str(ai_error)[:220]}"
                )

            # Store document for Chat with PDF
            doc_id = uuid.uuid4().hex

            DOCUMENTS[doc_id] = {
                "text": full_text,
                "filename": filename
            }

            session["doc_id"] = doc_id

            analysis = {
                **insights,
                "page_count": len(reader.pages),
                "word_count": len(full_text.split()),
                "filename": filename,
                "ai_status": ai_status
            }

            return render_template(
                "result.html",
                analysis=analysis
            )

        except Exception as error:

            path.unlink(missing_ok=True)

            flash(
                f"Could not analyze this PDF: {str(error)[:300]}",
                "error"
            )

            return redirect(url_for("home"))

    return render_template("index.html")


# --------------------------------------------------
# CHAT WITH PDF
# --------------------------------------------------

@app.route("/chat", methods=["POST"])
def chat():

    doc = DOCUMENTS.get(session.get("doc_id"))

    question = request.form.get(
        "question",
        ""
    ).strip()

    if not doc:

        return render_template(
            "chat.html",
            answer=(
                "Your document session has expired. "
                "Please upload the PDF again."
            ),
            question=question
        )

    if not question:
        return redirect(url_for("home"))

    prompt = f"""
You are ResearchMind, an intelligent Chat with PDF assistant.

Answer the user's question by carefully understanding
the supplied document.

IMPORTANT RULES:

1. Use relevant information from the document.
2. If the exact answer is not directly written, make a
   reasonable inference from related content.
3. Clearly label inferred answers:
   "Inferred from the document:"
4. If genuinely no relevant information exists, say so.
5. Use simple, natural English.
6. Use headings and bullet points where helpful.
7. For questions about the main objective, purpose or aim,
   identify what the document is trying to explain, teach,
   study or achieve.
8. Never invent facts, statistics, experiments or results.
9. Keep answers relevant to the question.
10. Explain technical topics in simple words without
    changing their meaning.

USER QUESTION:
{question}
"""

    try:

        answer = ask_gemini(
            prompt,
            doc["text"],
            max_chars=85000
        )

    except Exception as error:

        answer = (
            f"AI request failed: {str(error)[:350]}"
        )

    return render_template(
        "chat.html",
        answer=answer,
        question=question,
        filename=doc["filename"]
    )


# --------------------------------------------------
# RUN APPLICATION
# --------------------------------------------------

if __name__ == "__main__":

    app.run(debug=True)

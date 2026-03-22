"""
Resume Screening Application — Flask Backend
─────────────────────────────────────────────
Dependencies: flask, pymupdf, langchain-google-genai, langchain-core
Set GOOGLE_API_KEY env var for Gemini LLM analysis; omit for mock mode.
Get a free key at: https://aistudio.google.com/app/apikey
"""

import os
import json
import re
import fitz  # PyMuPDF
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5 MB limit
ALLOWED_EXTENSIONS = {"pdf"}


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────
def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


# ──────────────────────────────────────────────
# 1. PDF Parser
# ──────────────────────────────────────────────
def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extract plain text from PDF bytes using PyMuPDF."""
    text = ""
    try:
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        for page in doc:
            text += page.get_text()
        doc.close()
    except Exception as e:
        raise ValueError(f"Failed to parse PDF: {e}")
    return text.strip()


# ──────────────────────────────────────────────
# 2. ATS Keyword Score
# ──────────────────────────────────────────────
def compute_ats_score(resume_text: str, job_description: str) -> float:
    """
    Keyword-overlap ATS score (0–100).
    Tokenises both texts and returns the % of JD keywords
    that appear in the resume.
    """
    STOP_WORDS = {
        "the", "and", "for", "with", "that", "this", "are", "was",
        "have", "has", "had", "not", "you", "your", "our", "their",
        "from", "into", "also", "will", "been", "more", "than", "its",
    }

    def tokenize(text: str) -> set:
        tokens = re.findall(r"[a-zA-Z]{3,}", text.lower())
        return {t for t in tokens if t not in STOP_WORDS}

    jd_kw = tokenize(job_description)
    res_kw = tokenize(resume_text)

    if not jd_kw:
        return 0.0

    matched = jd_kw & res_kw
    return round(min((len(matched) / len(jd_kw)) * 100, 100), 2)


# ──────────────────────────────────────────────
# 3. LLM Analysis  (LangChain / Google Gemini)
#    Auto-falls back to mock if no API key.
# ──────────────────────────────────────────────
def analyze_with_llm(resume_text: str, job_description: str) -> dict:
    """Return structured LLM analysis: score, strengths, weaknesses, reasoning."""
    api_key = os.environ.get("GOOGLE_API_KEY", "")

    if not api_key:
        return _mock_llm_response(resume_text, job_description)

    try:
        from langchain_google_genai import ChatGoogleGenerativeAI
        from langchain_core.prompts import ChatPromptTemplate

        # gemini-1.5-flash is free-tier friendly and fast
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            temperature=0.2,
            google_api_key=api_key,
        )

        prompt = ChatPromptTemplate.from_messages([
            ("system", (
                "You are an expert technical recruiter. Evaluate the candidate's resume "
                "against the job description. Respond ONLY with a valid JSON object "
                "(no markdown, no extra text) with these exact keys:\n"
                "  score       – integer 0-100\n"
                "  strengths   – list of 3 concise bullet strings\n"
                "  weaknesses  – list of 3 concise bullet strings\n"
                "  reasoning   – one paragraph string explaining the score"
            )),
            ("human", (
                "### Job Description\n{jd}\n\n"
                "### Resume\n{resume}\n\n"
                "Return JSON only."
            )),
        ])

        chain = prompt | llm
        result = chain.invoke({"jd": job_description[:3000], "resume": resume_text[:3000]})
        raw = result.content.strip()

        # Strip possible markdown code fences
        raw = re.sub(r"^```(?:json)?", "", raw).strip()
        raw = re.sub(r"```$", "", raw).strip()

        return _validate_llm_output(json.loads(raw))

    except Exception as e:
        print(f"[Gemini Error] {e} — falling back to mock response")
        return _mock_llm_response(resume_text, job_description)


def _validate_llm_output(data: dict) -> dict:
    """Normalise and clamp LLM output fields."""
    score = max(0, min(100, int(data.get("score", 50))))
    strengths = data.get("strengths", ["N/A"])
    weaknesses = data.get("weaknesses", ["N/A"])
    reasoning = data.get("reasoning", "No reasoning provided.")
    if isinstance(strengths, str):
        strengths = [strengths]
    if isinstance(weaknesses, str):
        weaknesses = [weaknesses]
    return {
        "score": score,
        "strengths": strengths[:5],
        "weaknesses": weaknesses[:5],
        "reasoning": reasoning,
    }


def _mock_llm_response(resume_text: str, job_description: str) -> dict:
    """Deterministic mock so the app works without an OpenAI key."""
    ats = compute_ats_score(resume_text, job_description)
    mock_score = int(min(ats * 1.1, 100))
    return {
        "score": mock_score,
        "strengths": [
            "Relevant keywords identified in the resume.",
            "Clear document structure and readability.",
            "Experience section appears well-articulated.",
        ],
        "weaknesses": [
            "Some required skills from the JD may be missing.",
            "Quantified achievements could be more prominent.",
            "Tailoring the summary to this role would improve fit.",
        ],
        "reasoning": (
            f"[Mock Analysis — set GOOGLE_API_KEY for real Gemini results] "
            f"The resume matched approximately {ats:.0f}% of the job-description keywords. "
            "A real LLM would provide deeper semantic evaluation of experience, "
            "cultural fit, and role-specific competencies."
        ),
    }


# ──────────────────────────────────────────────
# Routes
# ──────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    """
    POST /analyze
    Accepts:  resume (PDF file), job_description (text)
    Returns:  JSON with scores, strengths, weaknesses, reasoning
    """
    # Input validation
    if "resume" not in request.files:
        return jsonify({"error": "No resume file uploaded."}), 400

    file = request.files["resume"]
    jd   = request.form.get("job_description", "").strip()

    if file.filename == "":
        return jsonify({"error": "No file selected."}), 400
    if not allowed_file(file.filename):
        return jsonify({"error": "Only PDF files are accepted."}), 400
    if not jd:
        return jsonify({"error": "Job description cannot be empty."}), 400

    # Parse PDF
    try:
        resume_text = extract_text_from_pdf(file.read())
    except ValueError as e:
        return jsonify({"error": str(e)}), 422

    if not resume_text:
        return jsonify({"error": "Could not extract text. Is the PDF scanned/image-only?"}), 422

    # Score
    ats_score  = compute_ats_score(resume_text, jd)
    llm_result = analyze_with_llm(resume_text, jd)
    llm_score  = llm_result["score"]

    # Weighted final score
    final_score = round(0.4 * ats_score + 0.6 * llm_score, 2)

    return jsonify({
        "ats_score":  ats_score,
        "llm_score":  llm_score,
        "final_score": final_score,
        "strengths":  llm_result["strengths"],
        "weaknesses": llm_result["weaknesses"],
        "reasoning":  llm_result["reasoning"],
    })


if __name__ == "__main__":
    app.run(debug=True)

# 🤖 LLM-Based Intelligent Resume Screening System

An AI-powered Resume Screening System that goes beyond traditional ATS (Applicant Tracking Systems) by combining **keyword matching** with **LLM-based reasoning**.

This project uses **Flask + NLP + LLM (LangChain)** to evaluate resumes against job descriptions, even when keywords don't exactly match.

---

## 🚀 Features

* 📄 Upload Resume (PDF)

* 🧠 Extract and process resume text

* 🔍 ATS-based keyword matching score

* 🤖 LLM-based intelligent evaluation

* 📊 Hybrid scoring system:

  ```
  Final Score = 0.4 × ATS Score + 0.6 × LLM Score
  ```

* 💡 Explainable AI output:

  * Strengths
  * Weaknesses
  * Logical reasoning

---

## 🧠 Why This Project?

Traditional ATS systems fail when:

* Keywords don't exactly match
* Skills are phrased differently

✅ This system solves that by:

* Using semantic understanding
* Applying LLM-based logical reasoning
* Providing explainable results

---

## 🏗️ Tech Stack

* **Backend:** Python, Flask
* **NLP:** spaCy (optional)
* **PDF Parsing:** PyMuPDF
* **LLM:** LangChain + OpenAI API
* **Frontend:** HTML, CSS

---

## 📁 Project Structure

```
resume-ai/
│
├── app.py
├── parser.py
├── ats.py
├── llm.py
├── utils.py
├── prompt.txt
├── requirements.txt
│
├── templates/
│   └── index.html
│
└── static/
    └── style.css
```

---

## ⚙️ Installation

1. Clone the repository:

```
git clone https://github.com/your-username/resume-ai.git
cd resume-ai
```

2. Create virtual environment:

```
python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate
```

3. Install dependencies:

```
pip install -r requirements.txt
```

4. Set your OpenAI API key:

```
export OPENAI_API_KEY=your_api_key   # Mac/Linux
set OPENAI_API_KEY=your_api_key      # Windows
```

---

## ▶️ Run the Application

```
python app.py
```

Open in browser:

```
http://127.0.0.1:5000
```

---

## 🖥️ Demo Workflow

1. Upload a resume (PDF)
2. Paste job description
3. Click "Analyze"
4. Get:

   * ATS Score
   * LLM Score
   * Final Score
   * Strengths & Weaknesses
   * Detailed reasoning

---

## 🧪 Example Output

```
ATS Score: 65%
LLM Score: 85%
Final Score: 78%

Strengths:
- Strong ML background
- Experience with CNN and NLP

Weaknesses:
- Missing explicit "Deep Learning" keyword

Reasoning:
Candidate demonstrates equivalent experience through neural networks.
```

---

## 🔥 Unique Selling Point

Unlike traditional systems, this project:

* Handles **semantic mismatches**
* Performs **logical reasoning using LLM**
* Provides **explainable hiring decisions**

---

## ⚡ Future Improvements

* 📈 Resume ranking (multiple candidates)
* 🧩 Skill ontology mapping
* 🧠 Embedding-based semantic search
* 📊 Dashboard with analytics
* 🔄 Feedback-based learning system

---

## 🙌 Contribution

Feel free to fork this repo and improve it!

---

## 📜 License

This project is for educational purposes.

---

## 👨‍💻 Author

**Shagnik Kar**
📧 [karshagnik@gmail.com](mailto:karshagnik@gmail.com)
📍 Kolkata, India

---

## ⭐ If you like this project

Give it a ⭐ on GitHub and share it!

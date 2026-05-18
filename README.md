# 🛡️ PhishGuard — Explainable Phishing Email Detection

> **Not just *what* is phishing — but *why*.**

PhishGuard is an AI-powered phishing email detector that goes beyond a simple verdict. It uses **DistilBERT + LIME** (Local Interpretable Model-agnostic Explanations) to show *exactly which words* made an email suspicious — explained in plain English that anyone can understand.

---

## ✨ Features

- **DistilBERT-based Detection** — context-aware embeddings that understand the *meaning* of words, not just frequency
- **XAI with LIME** — highlights the exact words that triggered the phishing verdict
- **Plain English Explanation** — LLaMA 3 (via Groq API) explains why an email is dangerous in simple language
- **Sender Analysis** — detects fake senders (e.g. brand name sent from Gmail = suspicious)
- **Subject Analysis** — subject line included in analysis
- **Interactive UI** — dark-themed web interface with highlighted email preview and word importance bars

---

## 🏗️ Architecture

```
phishguard.html              ← Frontend (HTML + CSS + JS)
      │
      │  POST /analyze { email, sender, subject }
      ▼
   app.py                    ← Flask Backend API
      │
      ├── explain.py         ← DistilBERT Prediction + LIME Explanation
      │       │
      │       └── model/phishing_pipeline.pkl  ← Trained Model
      │
      └── Groq API           ← LLaMA 3 for plain-English explanation
```

---


## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/sadiatasnimdhruba/Explainable-Phishing-Detection.git
cd Explainable-Phishing-Detection
```

### 2. Install dependencies
```bash
pip install flask flask-cors scikit-learn pandas numpy lime scipy torch transformers
```

### 3. Train the model
```bash
python train_model.py
```
> ⚠️ First run downloads DistilBERT (~250MB). On CPU this takes ~20-30 minutes.

This will create `model/phishing_pipeline.pkl`.

### 4. Start the backend server
```bash
python app.py
```
Server runs at `http://localhost:5000`

### 5. Open the frontend
Open `phishguard.html` in your browser. Done!

---

## 🧠 How It Works

### Step 1 — DistilBERT Embedding
Each email is converted into a **768-dimensional vector** using DistilBERT's `[CLS]` token embedding. Unlike TF-IDF which only counts words, BERT understands *context* — so "click to verify your bank account" and "click to verify your collaboration invite" produce different embeddings.

```
Email Text → DistilBertTokenizer → DistilBertModel → 768-dim vector
```

### Step 2 — Classification
A **Logistic Regression** classifier is trained on top of the BERT embeddings. Threshold is tuned to **0.75** to reduce false positives on legitimate emails.

### Step 3 — LIME Explanation
LIME perturbs the email text hundreds of times and observes how the model's prediction changes — identifying which specific words pushed the verdict toward Phishing or Safe.

### Step 4 — Plain English via LLM
The top suspicious words are sent to **LLaMA 3 (via Groq API)**, which writes a 3-sentence explanation in simple language for non-technical users.

---

## 📊 Model Performance

| Metric | Value |
|---|---|
| Model | DistilBERT + Logistic Regression |
| Training data | 2000 phishing + 2000 safe emails |
| Accuracy | ~97% |
| F1 Score | ~0.97 |
| Threshold | 0.75 (tuned) |
| Device | CPU / CUDA (auto-detected) |

---

## 🔍 Example Output

**Input:** `URGENT: Your account has been suspended! Click here: http://secure-verify.xyz`

**Output:**
- 🚨 **Verdict:** PHISHING (98% confidence)
- 🔴 Top signals: `suspended`, `urgent`, `click`, `verify`
- 💬 **Explanation:** *"This email shows classic warning signs of a scam. It uses urgent language to pressure you into acting quickly — a common trick so you don't have time to think. Legitimate organizations never demand immediate action via email."*

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Frontend | HTML, CSS, Vanilla JavaScript |
| Backend | Python, Flask |
| Embeddings | DistilBERT (`distilbert-base-uncased`) |
| Classifier | Logistic Regression (scikit-learn) |
| Explainability | LIME |
| LLM | LLaMA 3 via Groq API |
| Dataset | Phishing Email CSV (4000 samples used) |

---

## 📌 Why XAI (Explainable AI)?

Most phishing detectors just say **"this is spam"** — but they don't tell you *why*. PhishGuard uses Explainable AI so that:

- Non-technical users understand the reasoning
- Users learn to recognize phishing patterns themselves
- The system builds trust by being transparent

---

## 👩‍💻 Author

**Sadia Tasnim Dhruba**  
[GitHub](https://github.com/sadiatasnimdhruba)

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

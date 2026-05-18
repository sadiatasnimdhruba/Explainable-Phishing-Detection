from flask import Flask, request, jsonify
from flask_cors import CORS
import json
import urllib.request
from explain import explain_email, build_llm_prompt

app = Flask(__name__)
CORS(app)

GROQ_API_KEY = "GROQ_API_KEY"


def call_llm(prompt):
    """Call Groq LLM API for plain-English explanation"""
    payload = json.dumps({
        "model": "llama3-8b-8192",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 300
    }).encode("utf-8")

    req = urllib.request.Request(
        "https://api.groq.com/openai/v1/chat/completions",
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {GROQ_API_KEY}"
        },
        method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read())
            return data["choices"][0]["message"]["content"]
    except Exception as e:
        return generate_fallback_explanation(prompt)


def generate_fallback_explanation(prompt):
    """Rule-based fallback when API call fails"""
    if "Phishing" in prompt:
        return ("This email shows classic warning signs of a scam. "
                "It uses urgent language to pressure you into acting quickly, "
                "which is a common trick scammers use so you don't have time to think carefully. "
                "Legitimate organizations rarely demand immediate action via email.")
    else:
        return ("This email appears to be a normal, safe message. "
                "It uses everyday language without urgency or suspicious requests. "
                "However, always be cautious — if something feels off, trust your instincts.")


@app.route("/analyze", methods=["POST"])
def analyze():
    """
    POST { "email": "..." }
    Returns: verdict, confidence, highlighted words, plain-English explanation
    """
    data = request.get_json()
    if not data or "email" not in data:
        return jsonify({"error": "Please provide email text"}), 400

    email_text = data["email"].strip()
    if len(email_text) < 10:
        return jsonify({"error": "Email too short"}), 400

    # Step 1: ML prediction + LIME explanation
    result = explain_email(email_text, num_features=10)

    # Step 2: Build prompt for LLM
    prompt = build_llm_prompt(email_text, result)

    # Step 3: Get plain-English explanation
    explanation = call_llm(prompt)

    # Step 4: Return to frontend
    return jsonify({
        "verdict":              result["verdict"],
        "confidence":           result["confidence"],
        "phishing_probability": result["phishing_probability"],
        "top_words":            result["top_words"],
        "explanation":          explanation
    })


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "running", "model": "loaded", "threshold": 0.65})


if __name__ == "__main__":
    print("\n" + "="*50)
    print("  PhishGuard API Server (Upgraded)")
    print("  http://localhost:5000")
    print("="*50)
    print("  Threshold : 0.65 (reduced false positives)")
    print("  Features  : TF-IDF + Manual Engineering")
    print("="*50 + "\n")
    app.run(debug=True, port=5000)

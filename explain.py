
import pickle
import numpy as np
import torch
from lime.lime_text import LimeTextExplainer

# ── Load saved components ─────────────────────────────────────
with open("model/phishing_pipeline.pkl", "rb") as f:
    components = pickle.load(f)

tokenizer  = components["tokenizer"]
bert_model = components["bert_model"]
classifier = components["classifier"]
THRESHOLD  = components["threshold"]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
bert_model.to(DEVICE)
bert_model.eval()

class_names = ["Safe", "Phishing"]
explainer   = LimeTextExplainer(class_names=class_names)


def get_embedding(texts):
    """Convert texts → BERT embeddings"""
    encoded = tokenizer(
        list(texts),
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="pt"
    )
    encoded = {k: v.to(DEVICE) for k, v in encoded.items()}

    with torch.no_grad():
        output = bert_model(**encoded)

    return output.last_hidden_state[:, 0, :].cpu().numpy()


def predict_proba(texts):
    """LIME calls this — returns probability array"""
    embeddings = get_embedding(texts)
    return classifier.predict_proba(embeddings)


def explain_email(email_text, num_features=10):
    """
    Given email text → returns verdict, confidence, top words
    """
    proba         = predict_proba([email_text])[0]
    phishing_prob = proba[1]

    verdict    = "Phishing" if phishing_prob >= THRESHOLD else "Safe"
    confidence = phishing_prob if verdict == "Phishing" else proba[0]

    # LIME — perturbs text to find which words matter most
    exp = explainer.explain_instance(
        email_text,
        predict_proba,
        num_features=num_features,
        num_samples=300      # lower = faster, still accurate
    )

    top_words = []
    for word, weight in exp.as_list():
        direction = "phishing" if weight > 0 else "safe"
        top_words.append({
            "word":      word,
            "weight":    round(abs(weight), 4),
            "direction": direction
        })

    top_words.sort(key=lambda x: x["weight"], reverse=True)

    return {
        "verdict":              verdict,
        "confidence":           round(float(confidence), 4),
        "phishing_probability": round(float(phishing_prob), 4),
        "top_words":            top_words
    }


def build_llm_prompt(email_text, explanation):
    """LIME output → LLM prompt for plain-English explanation"""
    phishing_words = [w for w in explanation["top_words"] if w["direction"] == "phishing"]
    safe_words     = [w for w in explanation["top_words"] if w["direction"] == "safe"]

    phishing_list = ", ".join([f'"{w["word"]}"' for w in phishing_words[:5]])
    safe_list     = ", ".join([f'"{w["word"]}"' for w in safe_words[:3]])

    verdict    = explanation["verdict"]
    confidence = explanation["confidence"] * 100

    prompt = f"""You are a cybersecurity assistant helping non-technical users understand email safety.

An AI model analyzed an email and classified it as: {verdict} ({confidence:.0f}% confidence)

Suspicious words found: {phishing_list if phishing_words else "none"}
Safe words found: {safe_list if safe_words else "none"}

Email preview:
"{email_text[:200]}..."

Write 3 sentences in plain English explaining WHY this email is {verdict}.
- Simple language a grandparent can understand
- Mention the specific suspicious words
- Explain the scammer tactic (if phishing)
- No technical jargon
- Warm and helpful tone"""

    return prompt


# ── Quick test ────────────────────────────────────────────────
if __name__ == "__main__":
    tests = [
        ("PHISHING", """URGENT: Your account suspended! Click here immediately to verify.
         Failure to act in 24 hours = permanent closure. http://secure-verify.xyz"""),

        ("SAFE", """Dear Customer, Your subscription payment is successful!
         You can now enjoy content on Bongo. Charge: BDT 28.75. Valid till 12-04-2026.
         TrxID: d1773325. Happy watching, Bongo Support Team"""),

        ("SAFE", """Hi team, weekly standup tomorrow at 10am.
         Please prepare a brief update. Looking forward! Best regards, Sarah""")
    ]

    print("=" * 60)
    print("  DistilBERT LIME Test")
    print("=" * 60)

    for expected, email in tests:
        result = explain_email(email)
        icon   = "🔴" if result["verdict"] == "Phishing" else "🟢"
        match  = "✅" if result["verdict"] == expected else "❌ WRONG"
        print(f"\n  Expected: {expected} → Got: {icon} {result['verdict']} "
              f"({result['confidence']*100:.0f}%) {match}")
        for w in result["top_words"][:3]:
            tag = "🔴" if w["direction"] == "phishing" else "🟢"
            print(f"    {tag} '{w['word']}' → {w['weight']:.4f}")

    print("\n" + "=" * 60)

import pandas as pd
import numpy as np
import pickle
import os
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import DistilBertTokenizer, DistilBertModel
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, f1_score

print("=" * 55)
print("  PhishGuard — DistilBERT Phishing Classifier")
print("=" * 55)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"\n  Device: {DEVICE}")
print(f"  (CPU mode — will take ~20-30 mins)")

# ── 1. Load Data ──────────────────────────────────────────────
print("\n[1/5] Loading dataset...")
df = pd.read_csv("Phishing_Email.csv")
df = df.dropna(subset=["Email Text", "Email Type"])
df["Email Text"] = df["Email Text"].astype(str)


df_phish = df[df["Email Type"] == "Phishing Email"].sample(2000, random_state=42)
df_safe  = df[df["Email Type"] == "Safe Email"].sample(2000, random_state=42)
df_small = pd.concat([df_phish, df_safe]).sample(frac=1, random_state=42)

df_small["label"] = df_small["Email Type"].apply(
    lambda x: 1 if x == "Phishing Email" else 0
)

print(f"   Using {len(df_small)} emails (2000 phishing + 2000 safe)")
print(f"   Full dataset has {len(df)} emails")

X = df_small["Email Text"].to_numpy(dtype=str)
y = df_small["label"].to_numpy(dtype=int)

# ── 2. Split ──────────────────────────────────────────────────
print("\n[2/5] Splitting 80/20...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"   Train: {len(X_train)}  |  Test: {len(X_test)}")

# ── 3. Load DistilBERT ────────────────────────────────────────
print("\n[3/5] Loading DistilBERT tokenizer + model...")
print("   (Downloading ~250MB on first run — please wait...)")

tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
bert_model = DistilBertModel.from_pretrained("distilbert-base-uncased")
bert_model.eval()
bert_model.to(DEVICE)

print("   DistilBERT loaded!")

# ── 4. Extract BERT Embeddings ────────────────────────────────
def get_embeddings(texts, batch_size=32):
    """
    Convert texts → 768-dim BERT embeddings
    These capture CONTEXT, not just word frequency
    """
    all_embeddings = []
    total_batches = (len(texts) + batch_size - 1) // batch_size

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        batch_num = i // batch_size + 1

        if batch_num % 5 == 0 or batch_num == 1:
            print(f"   Batch {batch_num}/{total_batches}...", end="\r")

        # Tokenize — truncate to 128 tokens (emails are long, 128 captures key parts)
        encoded = tokenizer(
            list(batch),
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt"
        )
        encoded = {k: v.to(DEVICE) for k, v in encoded.items()}

        with torch.no_grad():
            output = bert_model(**encoded)

        # Use [CLS] token embedding — represents whole sentence meaning
        cls_embeddings = output.last_hidden_state[:, 0, :].cpu().numpy()
        all_embeddings.append(cls_embeddings)

    print()
    return np.vstack(all_embeddings)


print("\n[4/5] Extracting BERT embeddings...")
print("   Training set:")
X_train_emb = get_embeddings(X_train)
print("   Test set:")
X_test_emb  = get_embeddings(X_test)
print(f"   Embedding shape: {X_train_emb.shape}")
print(f"   (each email → 768 numbers representing its meaning)")

# ── 5. Train Classifier ───────────────────────────────────────
print("\n[5/5] Training classifier on BERT embeddings...")

model = LogisticRegression(
    max_iter=1000,
    C=1.0,
    class_weight="balanced",
    random_state=42
)
model.fit(X_train_emb, y_train)
print("   Model trained!")

# Evaluate
y_pred  = model.predict(X_test_emb)
y_proba = model.predict_proba(X_test_emb)[:, 1]

THRESHOLD = 0.75
y_pred_tuned = (y_proba >= THRESHOLD).astype(int)

print("\n  Default threshold 0.50:")
print(f"  Accuracy: {accuracy_score(y_test, y_pred)*100:.1f}%")
print(f"  F1:       {f1_score(y_test, y_pred):.4f}")
print(classification_report(y_test, y_pred, target_names=["Safe", "Phishing"]))

print(f"  Tuned threshold 0.75:")
print(f"  Accuracy: {accuracy_score(y_test, y_pred_tuned)*100:.1f}%")
print(f"  F1:       {f1_score(y_test, y_pred_tuned):.4f}")
print(classification_report(y_test, y_pred_tuned, target_names=["Safe", "Phishing"]))

# ── Save ──────────────────────────────────────────────────────
os.makedirs("model", exist_ok=True)
with open("model/phishing_pipeline.pkl", "wb") as f:
    pickle.dump({
        "tokenizer":  tokenizer,
        "bert_model": bert_model,
        "classifier": model,
        "threshold":  THRESHOLD,
        "type":       "distilbert"
    }, f)

print("\n  Saved → model/phishing_pipeline.pkl")
print("=" * 55)
print("  Done! Next: python explain.py to test")
print("=" * 55)

"""CyberShield backend: TF-IDF + Naive Bayes phishing detector (educational)."""
import re
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics import accuracy_score, precision_score, recall_score

app = Flask(__name__, static_folder="static", static_url_path="")

def preprocess(text: str) -> str:
    t = text.lower()
    t = re.sub(r"(https?://\S+|www\.\S+|hxxp\S+|\bbit\.ly\S*)", " urltoken ", t)
    t = re.sub(r"\d+", " numtoken ", t)
    return re.sub(r"[^a-z\s]", " ", t)

SIGNS = {
    "urgency": r"urgent|immediately|now|today|expire|suspend|block|hours|penalty|warning",
    "credentials": r"otp|password|pin|cvv|card|login|upi|aadhaar|kyc|verify|confirm",
    "link": r"urltoken|click|link",
    "reward": r"prize|winner|lottery|claim|free|refund|reward",
}

def train():
    df = pd.read_csv("data/messages.csv")
    y = (df["label"] == "phishing").astype(int)
    model = make_pipeline(TfidfVectorizer(preprocessor=preprocess, ngram_range=(1, 2)), MultinomialNB(alpha=0.5))
    X_tr, X_te, y_tr, y_te = train_test_split(df["text"], y, test_size=0.25, stratify=y, random_state=42)
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    metrics = {"test_size": len(y_te), "accuracy": round(accuracy_score(y_te, pred) * 100, 1),
               "precision": round(precision_score(y_te, pred, zero_division=0) * 100, 1),
               "recall": round(recall_score(y_te, pred, zero_division=0) * 100, 1)}
    model.fit(df["text"], y)  # final model uses all data
    return model, metrics

MODEL, METRICS = train()
print("Test metrics:", METRICS)

@app.get("/")
def home():
    return send_from_directory("static", "index.html")

@app.get("/metrics")
def metrics():
    return jsonify(METRICS)

@app.post("/analyse")
def analyse():
    msg = (request.get_json(silent=True) or {}).get("message", "").strip()
    if not msg or len(msg) > 5000:
        return jsonify(error="Send a message between 1 and 5000 characters."), 400
    tfidf, nb = MODEL.named_steps["tfidfvectorizer"], MODEL.named_steps["multinomialnb"]
    p = float(MODEL.predict_proba([msg])[0][1]) * 100
    vec = tfidf.transform([msg])
    names = tfidf.get_feature_names_out()
    lift = nb.feature_log_prob_[1] - nb.feature_log_prob_[0]
    present = [(names[i], lift[i]) for i in vec.nonzero()[1] if lift[i] > 0 and " " not in names[i] and names[i] not in ENGLISH_STOP_WORDS]
    top = [w for w, _ in sorted(present, key=lambda x: -x[1])[:6]]
    clean = preprocess(msg)
    signs = [k for k, rx in SIGNS.items() if re.search(rx, clean)]
    return jsonify(p=round(min(99.9, max(0.5, p)), 1), top=top, signs=signs)

if __name__ == "__main__":
    app.run(debug=False, port=5000)  # runs locally; messages are not sent elsewhere

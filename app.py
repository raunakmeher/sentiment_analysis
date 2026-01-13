from flask import Flask, render_template, request
import joblib
import re
import os

app = Flask(__name__)

model = joblib.load("final_sentiment_model.pkl")
tfidf = joblib.load("tfidf.pkl")

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', '', text)
    return text

@app.route("/", methods=["GET", "POST"])
def home():
    sentiment = None
    review_text = None  # IMPORTANT: None on GET

    if request.method == "POST":
        review_text = request.form.get("review", "")
        cleaned = clean_text(review_text)
        vec = tfidf.transform([cleaned])
        pred = model.predict(vec)[0]
        sentiment = "Negative" if pred == 1 else "Positive"

    return render_template(
        "index.html",
        sentiment=sentiment,
        review_text=review_text
    )

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)

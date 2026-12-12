from flask import Flask, render_template, request
import joblib
import sys
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SRC_DIR = os.path.join(BASE_DIR, "src")
sys.path.append(SRC_DIR)

from preprocessing import clean_text

app = Flask(__name__)

MODEL_DIR = os.path.join(BASE_DIR, "models")

model = joblib.load(os.path.join(MODEL_DIR, "disaster_model.pkl"))
tfidf = joblib.load(os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"))
threshold = joblib.load(os.path.join(MODEL_DIR, "classification_threshold.pkl"))


@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    probability = None
    tweet = ""

    error = None

    if request.method == "POST":
        tweet = request.form.get("tweet", "").strip()

        if not tweet:
            error = "Please enter some text before analyzing."

        elif len(tweet) > 1000:
            error = "Tweet is too long. Please enter text under 1000 characters."

        else:
            cleaned_tweet = clean_text(tweet)

            features = tfidf.transform([cleaned_tweet])
            probability = model.predict_proba(features)[0][1]

            if probability >= threshold:
                prediction = "Disaster Related"
            else:
                prediction = "Not Disaster Related"

    return render_template(
    "index.html",
    prediction=prediction,
    probability=probability,
    tweet=tweet,
    error=error
)


if __name__ == "__main__":
    app.run(debug=True)
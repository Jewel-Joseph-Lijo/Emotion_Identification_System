import os
from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

# Load the pre-trained models and vectorizer
emotion_model = joblib.load("models/emotion_model.pkl")
tfidf_vectorizer = joblib.load("models/tfidf_vectorizer.pkl")
label_encoder = joblib.load("models/label_encoder.pkl")

# Compatibility fix for RidgeClassifier loaded across scikit-learn versions
if not hasattr(emotion_model, "classes_") and hasattr(emotion_model, "_label_binarizer"):
    emotion_model.classes_ = emotion_model._label_binarizer.classes_

# Emotion display details
emotion_details = {
    "joy": {
        "name": "Joy",
        "description": "Happiness, excitement, and positivity.",
        "icon": "bi-emoji-laughing-fill",
        "card_bg": "bg-warning-subtle",
        "card_border": "border-warning",
        "badge_class": "bg-warning text-dark",
        "text_class": "text-warning-emphasis",
        "icon_bg": "bg-warning text-dark",
    },
    "sad": {
        "name": "Sad",
        "description": "Sadness, disappointment, and sorrow.",
        "icon": "bi-emoji-frown-fill",
        "card_bg": "bg-primary-subtle",
        "card_border": "border-primary",
        "badge_class": "bg-primary text-white",
        "text_class": "text-primary-emphasis",
        "icon_bg": "bg-primary text-white",
    },
    "anger": {
        "name": "Anger",
        "description": "Frustration, irritation, and dissatisfaction.",
        "icon": "bi-emoji-angry-fill",
        "card_bg": "bg-danger-subtle",
        "card_border": "border-danger",
        "badge_class": "bg-danger text-white",
        "text_class": "text-danger-emphasis",
        "icon_bg": "bg-danger text-white",
    },
    "fear": {
        "name": "Fear",
        "description": "Worry, nervousness, and uncertainty.",
        "icon": "bi-shield-exclamation",
        "card_bg": "bg-secondary-subtle",
        "card_border": "border-secondary",
        "badge_class": "bg-dark text-white border border-secondary",
        "text_class": "text-light",
        "icon_bg": "bg-dark text-white border border-secondary",
    },
    "love": {
        "name": "Love",
        "description": "Affection, care, and emotional attachment.",
        "icon": "bi-heart-fill",
        "card_bg": "bg-danger-subtle",
        "card_border": "border-danger-subtle",
        "badge_class": "bg-danger-subtle text-danger-emphasis border border-danger-subtle",
        "text_class": "text-danger-emphasis",
        "icon_bg": "bg-danger-subtle text-danger-emphasis border border-danger-subtle",
    },
    "surprise": {
        "name": "Surprise",
        "description": "Unexpected events and astonishment.",
        "icon": "bi-stars",
        "card_bg": "bg-info-subtle",
        "card_border": "border-info",
        "badge_class": "bg-info text-dark",
        "text_class": "text-info-emphasis",
        "icon_bg": "bg-info text-dark",
    },
}


@app.route("/", methods=["GET", "POST"])
def index():
    submitted_text = ""
    result = None
    error = None
    scroll_to_analyzer = False

    if request.method == "POST":
        scroll_to_analyzer = True
        submitted_text = request.form.get("text", "")

        if not submitted_text or not submitted_text.strip():
            error = "Please enter a sentence or paragraph before analyzing."
        else:
            try:
                # 1. Transform text with the existing TF-IDF vectorizer
                text_vector = tfidf_vectorizer.transform([submitted_text.strip()])

                # 2. Predict emotion using the existing Ridge Classifier
                predicted_code = emotion_model.predict(text_vector)

                # 3. Decode predicted label using the existing Label Encoder
                predicted_label = str(label_encoder.inverse_transform(predicted_code)[0]).strip().lower()

                result = emotion_details.get(predicted_label)
            except Exception:
                error = "Something went wrong while analyzing your text. Please try again."

    return render_template(
        "index.html",
        submitted_text=submitted_text,
        result=result,
        error=error,
        scroll_to_analyzer=scroll_to_analyzer,
    )

if __name__ == "__main__":
    app.run(debug=False)
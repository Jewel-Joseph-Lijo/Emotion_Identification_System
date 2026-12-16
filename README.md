# EmotionLens — AI Emotion Identification Web App

**EmotionLens** is a modern, responsive **Flask** web application that identifies human emotions from user-provided text using a pre-trained Machine Learning pipeline (**TF-IDF Vectorizer**, **Ridge Classifier**, and **Label Encoder**).

---

## Live Demo

> **Live Demo:** `[Coming Soon — Add your deployed URL here]`  
> *(Example: `https://emotionlens.onrender.com`)*

---

## Features

- **Real-Time Emotion Prediction:** Classifies any sentence or paragraph into one of six core emotions:
  - **Joy** — Happiness, excitement, and positivity
  - **Sad** — Sadness, disappointment, and sorrow
  - **Anger** — Frustration, irritation, and dissatisfaction
  - **Fear** — Worry, nervousness, and uncertainty
  - **Love** — Affection, care, and emotional attachment
  - **Surprise** — Unexpected events and astonishment
- **Dark Cybersecurity Glassmorphism UI:** Built with **Bootstrap 5**, **Bootstrap Icons**, **Plus Jakarta Sans**, translucent glass cards, ambient radial glow orbs, and responsive mobile-first design.
- **Interactive Input Controls:** Live character counter, `Clear Text` button, loading spinner during submission, input preservation after prediction, and empty/whitespace validation alerts.
- **Pre-Trained ML Pipeline:** Loads `models/emotion_model.pkl`, `models/tfidf_vectorizer.pkl`, and `models/label_encoder.pkl` once at startup via `joblib`.

---

## Project Structure

```text
EmotionLens/
├── app.py
├── models/
│   ├── emotion_model.pkl
│   ├── label_encoder.pkl
│   └── tfidf_vectorizer.pkl
├── templates/
│   └── index.html
├── training/
│   └── Emotion_Identification.ipynb
├── requirements.txt
└── README.md
```

---

## Tech Stack

- **Backend:** Python, Flask
- **NLP & Machine Learning:** Natural Language Processing (NLP), Scikit-learn (TF-IDF Vectorizer, Ridge Classifier, Label Encoder), Joblib, Jupyter Notebook (`.ipynb`)
- **Frontend:** HTML5, Bootstrap 5, Bootstrap Icons, JavaScript, Custom CSS (Glassmorphism)

---

## Getting Started (Run Locally)

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd "Emotion Identification System"
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Flask application**
   ```bash
   python app.py
   ```

4. **Open in your browser**
   ```text
   http://127.0.0.1:5000
   ```

---

## NLP & Machine Learning Pipeline

EmotionLens uses **Natural Language Processing (NLP)** to analyze unstructured text and classify emotional intent:

- **Feature Extraction (TF-IDF):** Converts raw user text into weighted numerical n-gram features using the pre-fitted `tfidf_vectorizer.pkl`, capturing both word importance and contextual patterns.
- **Emotion Classification (Ridge Classifier):** Evaluates the sparse TF-IDF feature vector with `emotion_model.pkl` to predict the encoded emotion category.
- **Label Decoding:** Maps the predicted class index back to one of the six emotion labels (`Joy`, `Sad`, `Anger`, `Fear`, `Love`, `Surprise`) via `label_encoder.pkl`.
- **Training Notebook (`training/`):** The `training/` directory contains the Jupyter Notebook (`.ipynb`) used for dataset preprocessing, NLP feature engineering, model training, and saving the trained artifacts to `models/`.

---

## How Prediction Works

1. User enters a sentence or paragraph in the web interface.
2. Flask validates the input (rejecting empty or whitespace-only submissions).
3. `tfidf_vectorizer.transform(...)` converts the text into TF-IDF features.
4. `emotion_model.predict(...)` predicts the encoded emotion class.
5. `label_encoder.inverse_transform(...)` decodes the emotion label and displays the matching result card on the same page.

---

## License

This project is open-source and available for educational and personal use only.

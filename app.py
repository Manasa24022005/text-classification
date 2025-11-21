import streamlit as st
from transformers import pipeline
from googletrans import Translator
import speech_recognition as sr
import librosa
import soundfile as sf
import pandas as pd
import matplotlib.pyplot as plt
import datetime
import os

# -----------------------------
# Load Model + Translator
# -----------------------------
emotion_classifier = pipeline("text-classification", 
                              model="j-hartmann/emotion-english-distilroberta-base", 
                              return_all_scores=True)

translator = Translator()

# -----------------------------
# Emotion Mapping
# -----------------------------
custom_map = {
    "anger": "Stress",
    "fear": "Anxiety",
    "sadness": "Overthinking",
    "joy": "Confident",
    "neutral": "Calm",
}

recommendations = {
    "Stress": [
        "Try a 2-minute deep breathing exercise.",
        "Drink water and take a short walk.",
        "Identify what triggered the stress."
    ],
    "Overthinking": [
        "Write down your thoughts to get clarity.",
        "Focus on what you can control.",
        "Try grounding techniques (5-4-3-2-1)."
    ],
    "Anxiety": [
        "Relax your shoulders and breathe slowly.",
        "Try a 30-second mindfulness pause.",
        "Talk to someone if anxiety persists."
    ],
    "Calm": [
        "Continue doing what keeps you balanced.",
        "Light stretching can maintain calmness.",
        "Reflect on today's positive moment."
    ],
    "Confident": [
        "Use your confidence to finish 1 important task.",
        "Celebrate small wins.",
        "Help someone — boosts self-esteem."
    ],
}

# -----------------------------
# CSV for History Tracking
# -----------------------------
HISTORY_FILE = "emotion_history.csv"

def save_history(text, emotion, score):
    now = datetime.datetime.now()
    entry = pd.DataFrame([[now, text, emotion, score]],
                         columns=["timestamp", "text", "emotion", "score"])

    if os.path.exists(HISTORY_FILE):
        old = pd.read_csv(HISTORY_FILE)
        new = pd.concat([old, entry], ignore_index=True)
        new.to_csv(HISTORY_FILE, index=False)
    else:
        entry.to_csv(HISTORY_FILE, index=False)

def load_history():
    if os.path.exists(HISTORY_FILE):
        return pd.read_csv(HISTORY_FILE)
    return None

# -----------------------------
# Speech to Text Function
# -----------------------------
def speech_to_text(audio_file):
    r = sr.Recognizer()
    with sr.AudioFile(audio_file) as source:
        audio_data = r.record(source)
        return r.recognize_google(audio_data)

# -----------------------------
# Prediction Function
# -----------------------------
def predict_emotion(text):
    result = emotion_classifier(text)[0]

    # take highest score label
    top = max(result, key=lambda x: x['score'])
    base_emotion = top['label']
    score = round(top['score'] * 100, 2)

    final_emotion = custom_map.get(base_emotion, "Calm")
    return final_emotion, score

# -----------------------------
# STREAMLIT UI
# -----------------------------
st.title("🧠 AI Emotional State Classifier (Advanced)")
st.write("Analyze your mood using text or voice input + history & visualizations.")

# Tabs
tab1, tab2, tab3 = st.tabs(["Text Analysis", "Voice Input", "Emotion History"])

# -----------------------------
# TAB 1 — TEXT INPUT
# -----------------------------
with tab1:
    user_text = st.text_area("Type how you're feeling today:", height=150)
    lang = st.selectbox("Select Input Language", 
                        ["English", "Hindi", "Tamil", "Kannada", "Telugu"])

    if st.button("Analyze Emotion"):
        if user_text.strip() != "":
            # Translate if non-English
            if lang != "English":
                translated = translator.translate(user_text, dest="en").text
            else:
                translated = user_text

            emotion, score = predict_emotion(translated)

            st.subheader(f"Detected Emotion: **{emotion}**")
            st.write(f"**Mood Score:** {score}/100")

            st.write("### Recommendations:")
            for r in recommendations[emotion]:
                st.write(f"- {r}")

            # Save history
            save_history(user_text, emotion, score)
        else:
            st.warning("Please type something!")

# -----------------------------
# TAB 2 — VOICE INPUT
# -----------------------------
with tab2:
    audio_file = st.file_uploader("Upload or record .wav audio", type=["wav"])

    if st.button("Analyze Voice Emotion"):
        if audio_file:
            text = speech_to_text(audio_file)
            st.write("Transcribed Text:", text)

            emotion, score = predict_emotion(text)
            st.subheader(f"Detected Emotion: **{emotion}**")
            st.write(f"**Mood Score:** {score}/100")

            for r in recommendations[emotion]:
                st.write(f"- {r}")

            save_history(text, emotion, score)
        else:
            st.warning("Please upload an audio file!")

# -----------------------------
# TAB 3 — HISTORY & VISUALIZATION
# -----------------------------
with tab3:
    data = load_history()

    if data is None:
        st.info("No history yet. Analyze emotion to generate data.")
    else:
        st.write("### Your Past Emotion Records:")
        st.dataframe(data)

        # Weekly summary
        st.write("### Weekly Emotion Summary")
        data['timestamp'] = pd.to_datetime(data['timestamp'])
        last_week = data[data['timestamp'] >= (datetime.datetime.now() - datetime.timedelta(days=7))]

        if not last_week.empty:
            common = last_week['emotion'].value_counts().idxmax()
            st.subheader(f"Your most common emotion this week: **{common}**")

        # Graph
        st.write("### Emotion Trend Graph")
        counts = data['emotion'].value_counts()

        fig, ax = plt.subplots()
        ax.bar(counts.index, counts.values)
        plt.xticks(rotation=45)
        st.pyplot(fig)

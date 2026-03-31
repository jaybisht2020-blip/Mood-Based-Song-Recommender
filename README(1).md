# 🎵 Mood-Based Song Recommender

A fun, lightweight Python app that recommends songs based on how you're feeling — powered by sentiment analysis using HuggingFace Transformers.

---

## 📌 What It Does

You type in a sentence describing your mood (e.g., *"I'm feeling really happy today"* or *"I'm stressed and tired"*), and the app:

1. Analyzes the sentiment/emotion of your input using a pre-trained NLP model
2. Maps your detected mood to a mood category (Happy, Sad, Angry, Calm, Energetic)
3. Recommends a curated list of songs that match that vibe

---

## 🧠 Concepts Applied

- Natural Language Processing (NLP)
- Pre-trained model inference (HuggingFace `transformers`)
- Sentiment / emotion classification
- Python data structures (dictionaries for mood-song mapping)

---

## 🗂️ Project Structure

```
mood-song-recommender/
│
├── recommender.py        # Main application logic
├── songs.py              # Mood-to-song mapping dictionary
├── requirements.txt      # Python dependencies
└── README.md             # You're reading it!
```

---

## ⚙️ Setup & Installation

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

### Step 1 — Clone the Repository

```bash
git clone https://github.com/your-username/mood-song-recommender.git
cd mood-song-recommender
```

### Step 2 — Install Dependencies

```bash
pip install -r requirements.txt
```

The main dependencies are:

```
transformers
torch
```

> **Note:** The first run will automatically download the pre-trained model (~260MB). This only happens once.

---

## ▶️ How to Use

Run the app from your terminal:

```bash
python recommender.py
```

You'll be prompted to describe your mood:

```
🎵 Mood-Based Song Recommender
--------------------------------
How are you feeling right now? I'm feeling super happy and excited!

🎯 Detected Mood: Happy
🎶 Here are some songs for you:

  1. Happy – Pharrell Williams
  2. Can't Stop the Feeling – Justin Timberlake
  3. Uptown Funk – Bruno Mars
  4. Good as Hell – Lizzo
  5. Walking on Sunshine – Katrina and the Waves
```

---

## 🧪 Example Inputs & Outputs

| Your Input | Detected Mood | Sample Recommendation |
|---|---|---|
| "I'm really happy today!" | Happy | *Happy* – Pharrell Williams |
| "I feel lonely and sad" | Sad | *The Night We Met* – Lord Huron |
| "I'm so angry and frustrated" | Angry | *Break Stuff* – Limp Bizkit |
| "I just want to relax" | Calm | *Weightless* – Marconi Union |
| "Let's get pumped up!" | Energetic | *Eye of the Tiger* – Survivor |

---

## 🔧 How It Works (Under the Hood)

```
User Input (text)
      ↓
HuggingFace Emotion Classifier
(j-hartmann/emotion-english-distilroberta-base)
      ↓
Emotion Label (e.g., "joy", "sadness", "anger")
      ↓
Mood Mapping Dictionary
      ↓
Song Recommendations (printed to console)
```

The model used is [`j-hartmann/emotion-english-distilroberta-base`](https://huggingface.co/j-hartmann/emotion-english-distilroberta-base), which classifies text into 7 emotions: joy, sadness, anger, fear, surprise, disgust, and neutral.

---

## 📈 Future Improvements

- Add a web interface using Streamlit or Flask
- Integrate Spotify API to play recommended songs directly
- Support multi-language mood detection
- Allow users to rate recommendations to improve suggestions

---

## 👤 Author

**Your Name**
VIT — Data Science / ML / AI Course
BYOP Capstone Project

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).

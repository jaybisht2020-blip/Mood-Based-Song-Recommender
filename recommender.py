# ─────────────────────────────────────────────
#  Mood-Based Song Recommender
#  BYOP Capstone Project — Data Science / ML / AI
#  Uses HuggingFace Transformers for emotion detection
# ─────────────────────────────────────────────

from transformers import pipeline

# ── Song Database ──────────────────────────────
SONGS = {
    "happy": [
        "Happy – Pharrell Williams",
        "Can't Stop the Feeling – Justin Timberlake",
        "Uptown Funk – Bruno Mars",
        "Good as Hell – Lizzo",
        "Walking on Sunshine – Katrina and the Waves",
        "Shake It Off – Taylor Swift",
        "I Gotta Feeling – The Black Eyed Peas",
    ],
    "sad": [
        "The Night We Met – Lord Huron",
        "Someone Like You – Adele",
        "Fix You – Coldplay",
        "Let Her Go – Passenger",
        "Skinny Love – Bon Iver",
        "Liability – Lorde",
        "When the Party's Over – Billie Eilish",
    ],
    "angry": [
        "Break Stuff – Limp Bizkit",
        "Killing in the Name – Rage Against the Machine",
        "Given Up – Linkin Park",
        "Numb – Linkin Park",
        "In the End – Linkin Park",
        "Bulls on Parade – Rage Against the Machine",
        "Down with the Sickness – Disturbed",
    ],
    "calm": [
        "Weightless – Marconi Union",
        "Clair de Lune – Debussy",
        "Experience – Ludovico Einaudi",
        "River Flows in You – Yiruma",
        "Gymnopédie No.1 – Erik Satie",
        "Holocene – Bon Iver",
        "Re: Stacks – Bon Iver",
    ],
    "energetic": [
        "Eye of the Tiger – Survivor",
        "Thunderstruck – AC/DC",
        "Lose Yourself – Eminem",
        "Till I Collapse – Eminem",
        "Stronger – Kanye West",
        "Power – Kanye West",
        "Jump – Kris Kross",
    ],
    "romantic": [
        "Perfect – Ed Sheeran",
        "All of Me – John Legend",
        "Thinking Out Loud – Ed Sheeran",
        "Make You Feel My Love – Adele",
        "Can't Help Falling in Love – Elvis Presley",
        "A Thousand Years – Christina Perri",
        "Lover – Taylor Swift",
    ],
    "neutral": [
        "Sunset Lover – Petit Biscuit",
        "Breathe – Télépopmusik",
        "Intro – The xx",
        "Bloom – The Paper Kites",
        "Coffee – beabadoobee",
        "Electric Feel – MGMT",
        "Golden – Harry Styles",
    ],
}

# ── Emotion → Mood Mapping ─────────────────────
EMOTION_TO_MOOD = {
    "joy":      "happy",
    "happiness":"happy",
    "sadness":  "sad",
    "grief":    "sad",
    "anger":    "angry",
    "disgust":  "angry",
    "fear":     "calm",       # calming music helps with anxiety
    "surprise": "energetic",
    "neutral":  "neutral",
    "love":     "romantic",
    "optimism": "happy",
}

# ── Load Model ─────────────────────────────────
def load_model():
    print("\n⏳ Loading emotion detection model (first run may take a moment)...")
    classifier = pipeline(
        "text-classification",
        model="j-hartmann/emotion-english-distilroberta-base",
        top_k=1
    )
    print("✅ Model ready!\n")
    return classifier

# ── Detect Mood ────────────────────────────────
def detect_mood(text, classifier):
    results = classifier(text)
    # Handle both list-of-list and list formats
    if isinstance(results[0], list):
        top = results[0][0]
    else:
        top = results[0]

    emotion = top["label"].lower()
    confidence = top["score"]
    mood = EMOTION_TO_MOOD.get(emotion, "neutral")
    return emotion, mood, confidence

# ── Display Recommendations ────────────────────
def show_recommendations(mood, emotion, confidence):
    songs = SONGS.get(mood, SONGS["neutral"])
    print(f"🎯 Detected Emotion : {emotion.capitalize()}  (confidence: {confidence:.0%})")
    print(f"🎵 Mood Category    : {mood.capitalize()}")
    print("\n🎶 Here are some songs for you:\n")
    for i, song in enumerate(songs, 1):
        print(f"   {i}. {song}")
    print()

# ── Main Loop ──────────────────────────────────
def main():
    print("=" * 45)
    print("   🎵  Mood-Based Song Recommender")
    print("=" * 45)

    classifier = load_model()

    while True:
        user_input = input("How are you feeling right now?\n> ").strip()

        if not user_input:
            print("⚠️  Please type something about your mood.\n")
            continue

        if user_input.lower() in ("quit", "exit", "q"):
            print("\n👋 Thanks for using the Mood Recommender. Enjoy the music!")
            break

        emotion, mood, confidence = detect_mood(user_input, classifier)
        print()
        show_recommendations(mood, emotion, confidence)

        again = input("Try another mood? (yes / no): ").strip().lower()
        print()
        if again not in ("yes", "y"):
            print("👋 Thanks for using the Mood Recommender. Enjoy the music!")
            break

if __name__ == "__main__":
    main()

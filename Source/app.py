import streamlit as st
import torch
import re
from collections import defaultdict, Counter
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import pandas as pd
import matplotlib.pyplot as plt

# --- Load fine-tuned model and tokenizer ---
MODEL_PATH = "./emoberta-whatsapp"

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
model.eval()

label_map = ['neutral', 'joy', 'surprise', 'sadness', 'anger', 'disgust', 'fear']

st.title("WhatsApp Emotion Analyzer 🤖📱")

uploaded_file = st.file_uploader("Upload WhatsApp Chat (.txt)", type="txt")

if uploaded_file:
    lines = uploaded_file.read().decode("utf-8").splitlines()

    message_data = []
    pattern = re.compile(r"\d{2}/\d{2}/\d{2}, \d{1,2}:\d{2}\s(?:AM|PM|am|pm)?\s?-\s([^:]+):\s(.+)")

    for line in lines:
        match = pattern.search(line)
        if match:
            speaker = match.group(1).strip()
            message = match.group(2).strip()
            if not message.lower().startswith("<media omitted>") and not message.lower().startswith("you deleted"):
                message_data.append((speaker, message))

    if not message_data:
        st.warning("No valid messages found.")
    else:
        st.info(f"Found {len(message_data)} messages from {len(set(x[0] for x in message_data))} speakers.")

        speaker_emotions = defaultdict(list)

        progress_bar = st.progress(0)
        for idx, (speaker, text) in enumerate(message_data):
            input_text = f"[{speaker}] {text}"
            inputs = tokenizer(input_text, return_tensors="pt", truncation=True, padding=True)
            with torch.no_grad():
                logits = model(**inputs).logits
                pred = torch.argmax(logits, dim=1).item()
            speaker_emotions[speaker].append(pred)

            progress_bar.progress((idx + 1) / len(message_data))

        # Show dominant emotion per speaker
        st.subheader("Speaker Dominant Emotions 🎭")
        for speaker, preds in speaker_emotions.items():
            most_common = Counter(preds).most_common(1)[0][0]
            st.markdown(f"- **{speaker}**: `{label_map[most_common]}`")

        st.success("Emotion detection completed!")


        st.subheader("Overall Emotion Distribution 📊")

        # Flatten all predictions across all speakers
        all_preds = [emotion for preds in speaker_emotions.values() for emotion in preds]
        emotion_counts = Counter(all_preds)

        # Convert to DataFrame for plotting
        df_emotions = pd.DataFrame({
            "Emotion": [label_map[i] for i in emotion_counts.keys()],
            "Count": list(emotion_counts.values())
        }).sort_values(by="Count", ascending=False)

        # Plot with Matplotlib
        fig, ax = plt.subplots()
        bars = ax.bar(df_emotions["Emotion"], df_emotions["Count"], color="skyblue")
        ax.set_ylabel("Message Count")
        ax.set_title("Emotion Distribution Across Chat")

        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2.0, height, str(height), ha='center', va='bottom')

        st.pyplot(fig)

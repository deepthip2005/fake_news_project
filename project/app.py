import streamlit as st
import torch
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
import re
import string
from nltk.corpus import stopwords
import nltk
import os

# Download NLTK stopwords if not already present
try:
    nltk.data.find('corpora/stopwords')
except nltk.downloader.DownloadError:
    nltk.download('stopwords')

# --- Configuration ---
MODEL_PATH = "./fake_news_model"

# Check if model exists
if not os.path.exists(MODEL_PATH):
    st.error(f"Model directory '{MODEL_PATH}' not found. Please run `python train.py` first to train and save the model.")
    st.stop()

# --- Model Loading (Cached) ---
@st.cache_resource
def load_model_and_tokenizer():
    """
    Loads the trained model and tokenizer from the specified path.
    Uses st.cache_resource to avoid reloading on every interaction.
    """
    st.spinner("Loading model...")
    try:
        model = DistilBertForSequenceClassification.from_pretrained(MODEL_PATH)
        tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_PATH)
        device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
        model.to(device)
        model.eval()
        return model, tokenizer, device
    except Exception as e:
        st.error(f"Error loading model: {e}")
        st.stop()

model, tokenizer, device = load_model_and_tokenizer()

# --- Text Preprocessing Functions ---
def clean_text(text):
    """
    Cleans text by removing punctuation, converting to lowercase, and removing extra spaces.
    """
    text = str(text).lower()
    text = re.sub(f'[{re.escape(string.punctuation)}]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def remove_stopwords(text):
    """
    Removes common stopwords from text.
    """
    stop_words = set(stopwords.words('english'))
    words = text.split()
    filtered_words = [word for word in words if word not in stop_words]
    return " ".join(filtered_words)

# --- Prediction Function ---
def predict(text):
    """
    Classifies the input text as fake or real news.
    Returns the predicted label and a confidence score.
    """
    # Preprocess the input text
    cleaned_text = remove_stopwords(clean_text(text))

    # Tokenize the text
    encodings = tokenizer(
        cleaned_text,
        truncation=True,
        padding=True,
        return_tensors="pt"
    )
    
    # Move tensors to the correct device
    input_ids = encodings['input_ids'].to(device)
    attention_mask = encodings['attention_mask'].to(device)

    # Get model output
    with torch.no_grad():
        outputs = model(input_ids, attention_mask=attention_mask)
        logits = outputs.logits
        probabilities = torch.softmax(logits, dim=-1)

    # Get predicted class and confidence
    prediction = torch.argmax(probabilities, dim=-1).item()
    confidence = probabilities[0, prediction].item()
    
    return "REAL" if prediction == 1 else "FAKE", confidence

# --- Streamlit UI ---
st.set_page_config(page_title="Fake News Detector", layout="centered")

st.title("🗞️ Fake News Detection System")
st.markdown("Enter a news headline or article text below and click 'Check' to see if it's likely fake or real news.")

# Text input box
news_text = st.text_area(
    "Enter News Text Here", 
    height=200,
    placeholder="Paste your news article or headline here..."
)

# Check button
if st.button("Check", use_container_width=True, type="primary"):
    if news_text:
        with st.spinner('Classifying...'):
            label, confidence = predict(news_text)

        st.subheader("Classification Result")
        
        # Display results with different colors for FAKE and REAL
        if label == "FAKE":
            st.markdown(
                f"<div style='background-color: #f8d7da; padding: 15px; border-radius: 10px; border-left: 5px solid #dc3545;'>"
                f"<h4>Prediction: <span style='color: #dc3545;'>FAKE NEWS</span></h4>"
                f"<p>Confidence: {confidence:.2%}</p>"
                f"</div>",
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f"<div style='background-color: #d4edda; padding: 15px; border-radius: 10px; border-left: 5px solid #28a745;'>"
                f"<h4>Prediction: <span style='color: #28a745;'>REAL NEWS</span></h4>"
                f"<p>Confidence: {confidence:.2%}</p>"
                f"</div>",
                unsafe_allow_html=True
            )
    else:
        st.warning("Please enter some text to analyze.")

# Add a simple footer
st.markdown("---")
st.markdown("Built with 🤗 Transformers and Streamlit.")
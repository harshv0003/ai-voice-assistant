import streamlit as st
from streamlit.components.v1 import html
import requests
import base64
import os
from dotenv import load_dotenv
from pymongo import MongoClient
from datetime import datetime
from streamlit_mic_recorder import mic_recorder
from pydub import AudioSegment
from io import BytesIO
import logging
from functools import lru_cache

# ========================
# Setup Logging
# ========================
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ========================
# Load environment variables
# ========================
load_dotenv()

# ========================
# API Endpoints (SANITIZED)
# ========================
AUDIO_API_URL = "https://api.example.com/xxx/audio/"
TEXT_API_URL = "https://api.example.com/xxx/text/"
# 'xxx' is used to mask actual production endpoints for security reasons.

# ========================
# MongoDB Connection (SECURE)
# ========================
MONGO_URI = os.getenv("MONGO_URI")  # Loaded from .env file (not exposed publicly)

try:
    if MONGO_URI:
        client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
        client.admin.command('ping')
        db = client.get_database("sample_voicebot_db")
        collection = db.get_collection("sample_conversations")
    else:
        collection = None
        logger.warning("MONGO_URI not found. Running without DB.")
except Exception as e:
    logger.error(f"Failed to connect to MongoDB: {e}")
    collection = None

# ========================
# Helper Functions
# ========================
def get_base64_of_bin_file(bin_file):
    try:
        with open(bin_file, 'rb') as f:
            return base64.b64encode(f.read()).decode()
    except Exception as e:
        logger.error(f"Error encoding file: {e}")
        return None

def save_to_mongodb(query, response, input_language, domain, timestamp):
    if collection is None:
        return
    try:
        collection.insert_one({
            "query": query,
            "response": response,
            "input_language": input_language,
            "domain": domain,
            "timestamp": timestamp
        })
    except Exception as e:
        logger.error(f"MongoDB save error: {e}")

def preprocess_audio(file_content: bytes, max_duration: float = 30.0) -> bytes:
    try:
        audio = AudioSegment.from_file(BytesIO(file_content))
        audio = audio[:int(max_duration * 1000)]
        audio = audio.set_channels(1).set_frame_rate(16000).normalize()
        audio = audio.low_pass_filter(8000)

        wav_buffer = BytesIO()
        audio.export(wav_buffer, format="wav", parameters=["-acodec", "pcm_s16le"])
        return wav_buffer.getvalue()
    except Exception as e:
        logger.error(f"Audio processing error: {e}")
        raise

@lru_cache(maxsize=100)
def send_audio_to_api(audio_bytes: bytes):
    try:
        processed_audio = preprocess_audio(audio_bytes)
        files = {"file": ("audio.wav", processed_audio, "audio/wav")}
        res = requests.post(AUDIO_API_URL, files=files, timeout=30)
        res.raise_for_status()
        return res.json()
    except Exception as e:
        logger.error(f"Audio API error: {e}")
        return None

def send_text_to_api(query: str):
    try:
        res = requests.post(TEXT_API_URL, data={"query": query}, timeout=30)
        res.raise_for_status()
        return res.json()
    except Exception as e:
        logger.error(f"Text API error: {e}")
        return None

# ========================
# Streamlit Config
# ========================
st.set_page_config(page_title="AI Voice Assistant", page_icon="🎙️")

# ========================
# UI Header
# ========================
st.title("🎙️ AI Voice Assistant")
st.caption("Your Smart Virtual Assistant")

# ========================
# Session State
# ========================
if "messages" not in st.session_state:
    st.session_state.messages = []

# ========================
# Chat Display
# ========================
for msg in st.session_state.messages:
    role = "👤" if msg["role"] == "user" else "🤖"
    st.markdown(f"{role} {msg['content']}")

# ========================
# Input Section
# ========================
query = st.chat_input("Type your message...")

audio = mic_recorder(start_prompt="🎤 Record", stop_prompt="Stop")

# ========================
# Audio Handling
# ========================
if audio and audio.get("bytes"):
    result = send_audio_to_api(audio["bytes"])
    if result:
        user_q = result.get("transcribed_query", "")
        bot_res = result.get("response", "")

        st.session_state.messages.append({"role": "user", "content": user_q})
        st.session_state.messages.append({"role": "assistant", "content": bot_res})

        save_to_mongodb(user_q, bot_res,
                        result.get("input_language", "en"),
                        result.get("classified_domain", "general"),
                        datetime.now())

        st.rerun()

# ========================
# Text Handling
# ========================
if query:
    result = send_text_to_api(query)
    if result:
        bot_res = result.get("response", "")

        st.session_state.messages.append({"role": "user", "content": query})
        st.session_state.messages.append({"role": "assistant", "content": bot_res})

        save_to_mongodb(query, bot_res,
                        result.get("input_language", "en"),
                        result.get("classified_domain", "general"),
                        datetime.now())

        st.rerun()

# ========================
# Footer
# ========================
st.markdown("---")
st.caption("⚡ Powered by Generative AI • Demo Project")
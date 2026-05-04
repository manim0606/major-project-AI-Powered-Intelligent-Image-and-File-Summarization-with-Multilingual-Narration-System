from fileinput import filename

import pytesseract
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
# =======================
# LOAD .env
# =======================
from pathlib import Path
from dotenv import load_dotenv

env_path = Path(__file__).parent / ".env"
load_dotenv(dotenv_path=env_path)

# =======================
# IMPORTS
# =======================
from flask import Flask, render_template, request, jsonify, send_file
import os
import asyncio

from langdetect import detect
import google.generativeai as genai
import edge_tts

from ultralytics import YOLO

from utils.extractor import extract_text


# ===================================================
# APP SETUP
# ===================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
AUDIO_FOLDER = os.path.join(BASE_DIR, "static", "audio")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(AUDIO_FOLDER, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024


# ===================================================
# GEMINI CONFIG
# ===================================================
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise RuntimeError("GEMINI_API_KEY not found in .env")

genai.configure(api_key=GEMINI_API_KEY)

gemini_model = genai.GenerativeModel("gemini-2.5-flash")


# ===================================================
# YOLOv8 OBJECT DETECTION
# ===================================================
try:
    yolo_model = YOLO("yolov8n.pt")
    print("YOLOv8 loaded successfully")
except Exception as e:
    print("YOLO load failed:", e)
    yolo_model = None


def detect_objects(image_path):

    if yolo_model is None:
        return []

    try:
        results = yolo_model(image_path)

        detected = set()

        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                label = yolo_model.names[cls_id]
                detected.add(label)

        return list(detected)

    except Exception as e:
        print("Object detection error:", e)
        return []


# ===================================================
# GLOBAL STATE
# ===================================================
original_summary = ""
current_summary = ""
current_language = "en"
current_audio_path = ""
current_objects = []


# ===================================================
# VOICE MAP
# ===================================================
VOICE_MAP = {
    "en": {"male": "en-IN-PrabhatNeural", "female": "en-IN-NeerjaNeural"},
    "te": {"male": "te-IN-MohanNeural", "female": "te-IN-ShrutiNeural"},
    "hi": {"male": "hi-IN-MadhurNeural", "female": "hi-IN-SwaraNeural"},
    "ta": {"male": "ta-IN-ValluvarNeural", "female": "ta-IN-PallaviNeural"},
    "ja": {"male": "ja-JP-KeitaNeural", "female": "ja-JP-NanamiNeural"}
}


# ===================================================
# TEXT CLEANING
# ===================================================
def clean_text(text):

    text = text.replace("\n", " ")
    text = text.replace("•", "")

    return " ".join(text.split())


# ===================================================
# CLEAN TEXT FOR TTS
# ===================================================
def clean_text_for_tts(text, max_length=2000):

    import re

    text = text.replace("\n", " ")

    # remove markdown symbols
    text = re.sub(r"[*#•\-]", "", text)

    text = re.sub(r"\s+", " ", text)

    return text.strip()[:max_length]

# ===================================================
# WEB PAGES
# ===================================================
@app.route("/")
def upload_page():
    return render_template("upload.html")


@app.route("/summary")
def summary_page():
    return render_template("summary.html")


# ===================================================
# GET SUMMARY
# ===================================================
@app.route("/get_summary")
def get_summary():

    if not current_summary:
        return jsonify({"error": "No summary available"}), 400

    return jsonify({
        "summary": current_summary,
        "language": current_language,
        "objects": current_objects
    })


# ===================================================
# SUMMARIZE / OBJECT DETECT
# ===================================================
@app.route("/summarize", methods=["POST"])
def summarize():

    global current_summary, current_language, original_summary, current_objects

    file = request.files.get("file")

    if not file:
        return jsonify({"error": "No file uploaded"}), 400

    file_path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(file_path)

    filename = file.filename.lower()

    # ===================================
    # TEXT EXTRACTION
    # ===================================
    text = extract_text(file_path)

    if text:
        text = clean_text(text)

    # ===================================
    # IF TEXT EXISTS → SUMMARIZE
    # ===================================
    if text and len(text.strip()) > 20:

        try:
            detected_language = detect(text)
        except:
            detected_language = "en"

        current_language = detected_language
        current_objects = []

        prompt = f"""
You are an expert document analyst and professional summarizer.

Create a structured HUMAN-LIKE summary.

Instructions:

1. Detect section headings or slide titles.
2. Keep headings exactly as written.
3. Summarize each section with 2–4 bullet points.
4. Remove repetition.
5. Keep important keywords.

Document Text:
{text}

Example Output:

Heading
• key idea
• key idea

Use the same language as the document: {detected_language}
"""

        try:

            response = gemini_model.generate_content(prompt)

            summary_text = response.text.strip()

            original_summary = summary_text
            current_summary = summary_text

            return jsonify({
                "summary": current_summary,
                "language": current_language,
                "objects": []
            })

        except Exception as e:

            print("Gemini error:", e)

            return jsonify({"error": "Summarization failed"}), 500

    # ===================================
    # IF NO TEXT → OBJECT DETECTION
    # ===================================
    else:
        if filename.endswith((".png", ".jpg", ".jpeg")):
            current_objects = detect_objects(file_path)

    if not current_objects:
        current_summary = "No text detected and no recognizable objects found."

    else:
        from PIL import Image

        objects_text = ", ".join(current_objects)
        image = Image.open(file_path)

        prompt = f"""
The following objects were detected in an image:
{objects_text}

Describe what is happening in the image in one short natural sentence.

Rules:
- Describe the scene like a human
- Mention important characters if recognizable
- Maximum 20 words
"""

        try:
            response = gemini_model.generate_content([prompt, image])
            description = response.text.strip()

            current_summary = (
                "Detected Objects:\n"
                + "\n".join(f"• {obj}" for obj in current_objects)
                + "\n\nImage Description:\n"
                + description
            )

        except Exception as e:
            print("Gemini description error:", e)

            current_summary = (
                "Detected Objects:\n"
                + "\n".join(f"• {obj}" for obj in current_objects)
            )

    original_summary = current_summary
    current_language = "en"

    return jsonify({
        "summary": current_summary,
        "language": "en",
        "objects": current_objects
    })
# ===================================================
# TRANSLATION
# ===================================================
@app.route("/translate", methods=["POST"])
def translate():

    global current_summary, current_language

    data = request.get_json()
    target_lang = data.get("language")

    if not original_summary:
        return jsonify({"error": "No summary available"}), 400

    prompt = f"""
Translate the following text into {target_lang}.

Keep bullet points and structure.

Text:
{original_summary}
"""

    try:

        response = gemini_model.generate_content(prompt)

        translated_text = response.text.strip()

        current_summary = translated_text
        current_language = target_lang

        return jsonify({
            "translated": translated_text
        })

    except Exception as e:

        print("Translation error:", e)

        return jsonify({"error": "Translation failed"}), 500


# ===================================================
# TEXT TO SPEECH
# ===================================================
@app.route("/speak", methods=["POST"])
def speak():

    global current_audio_path

    data = request.get_json()

    gender = data.get("gender")
    language = data.get("language")

    if not current_summary:
        return jsonify({"error": "No summary text"}), 400

    if language not in VOICE_MAP:
        return jsonify({"error": "Unsupported language"}), 400

    voice = VOICE_MAP[language][gender]

    safe_text = clean_text_for_tts(current_summary)

    filename = f"summary_{language}_{gender}.mp3"
    audio_path = os.path.join(AUDIO_FOLDER, filename)

    try:

        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        loop.run_until_complete(
            generate_audio(safe_text, voice, audio_path)
        )

        loop.close()

    except Exception as e:

        return jsonify({"error": str(e)}), 500

    current_audio_path = audio_path

    return jsonify({
        "audio": f"/static/audio/{filename}"
    })


async def generate_audio(text, voice, output_path):

    communicate = edge_tts.Communicate(
        text=text,
        voice=voice
    )

    await communicate.save(output_path)


# ===================================================
# DOWNLOAD AUDIO
# ===================================================
@app.route("/download_audio")
def download_audio():

    if not current_audio_path:
        return "No audio generated yet", 400

    return send_file(current_audio_path, as_attachment=True)


# ===================================================
# RUN APP
# ===================================================
if __name__ == "__main__":
    app.run(debug=True)
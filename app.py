from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import os
import requests
from model import predict_image

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent"

app = Flask(__name__)
CORS(app)


@app.route("/")
def home():
    return send_from_directory(os.path.join(app.root_path, "static"), "index.html")


@app.route("/health")
def health():
    return "✅ DoctorAI Backend Running"


@app.route("/api/predict", methods=["POST"])
def predict():
    if not os.environ.get("HF_TOKEN"):
        return jsonify({"error": "Server is not configured: HF_TOKEN is missing."}), 500

    file = request.files.get("image")
    if file is None or file.filename == "":
        return jsonify({"error": "No image uploaded. Send an image file in the 'image' field."}), 400

    try:
        plant, disease, confidence = predict_image(file)
    except Exception as exc:
        return jsonify({"error": f"Hugging Face call failed: {exc}"}), 502

    return jsonify({
        "plant_name": plant,
        "disease": disease,
        "confidence": confidence
    })


@app.route("/api/chat", methods=["POST"])
def chat():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return jsonify({"error": "Server is not configured: GEMINI_API_KEY is missing."}), 500

    data = request.get_json(silent=True) or {}
    user_message = data.get("message")
    if not isinstance(user_message, str) or not user_message.strip():
        return jsonify({"error": "No message provided. Send JSON with a non-empty 'message' field."}), 400

    payload = {
        "system_instruction": {
            "parts": [{"text": "You are FloraBot, an AI plant health assistant helping farmers."}]
        },
        "contents": [
            {"role": "user", "parts": [{"text": user_message}]}
        ],
        "generationConfig": {"temperature": 0.5}
    }

    try:
        response = requests.post(
            GEMINI_URL,
            headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
            json=payload,
            timeout=30
        )
    except Exception as exc:
        return jsonify({"error": f"Gemini chat call failed: {exc}"}), 502

    if response.status_code != 200:
        try:
            reason = response.json().get("error", {}).get("message", response.text)
        except Exception:
            reason = response.text
        return jsonify({"error": f"Gemini chat call failed: {reason}"}), 502

    try:
        reply = response.json()["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError, TypeError, ValueError):
        return jsonify({"error": "Gemini chat call failed: no reply text in the response."}), 502

    return jsonify({"reply": reply})

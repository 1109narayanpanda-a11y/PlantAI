from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import base64
import io
import json
import os
import requests
from PIL import Image
from model import predict_details

GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"

VISION_PROMPT = (
    "You are an expert plant doctor for farmers in India. Look at this leaf photo.\n"
    "Identify the plant and the disease. If the leaf is healthy, disease is 'Healthy'.\n"
    "A local model guessed these labels: {hints}. Use them only as a hint. Trust your own eyes.\n"
    "Use common names: Tomato, Potato, Okra (Ladyfinger), Brinjal, Chilli, Corn, Wheat, Rice, etc.\n"
    "If there is no leaf in the photo, use plant_name 'Unknown' and disease 'Unknown'.\n"
    "Give confidence as a number from 0 to 100. Be honest about it.\n"
    "Give 4 to 5 short treatment and prevention steps in simple Hinglish.\n"
    "Reply with JSON only, in this exact shape:\n"
    '{{"plant_name": "", "disease": "", "confidence": 0, '
    '"solution": ["step 1", "step 2"]}}'
)

GENERIC_SOLUTION = [
    "Bimari wale patte tod kar door phenko. Zameen par girne na do.",
    "Pani sirf jad ke paas subah dalo. Patton par pani mat dalo.",
    "Paudhon ke beech fasla rakho taaki hawa chale.",
    "Nazdeeki Krishi Kendra se dawa poochho aur label ke hisaab se spray karo.",
]

SOLUTIONS = {
    "Scab": [
        "Bimari wale patte aur phal tod kar door phenko.",
        "Zameen par gire hue patte safai se hatao.",
        "Branches chhodo (pruning) taaki hawa aur dhoop andar jaye.",
        "Fungicide (Myclobutanil ya Captan) label ke hisaab se spray karo.",
        "Agli baar disease-resistant variety lagao.",
    ],
    "Black Rot": [
        "Rogi hisse (patte, phal, bel) kaat kar door phenko.",
        "Zameen par gire phal aur patte hatao.",
        "Pruning karo taaki hawa aur dhoop andar jaye.",
        "Copper ya Mancozeb spray label ke hisaab se karo.",
        "Pani patton par mat dalo, sirf mitti me do.",
    ],
    "Cedar Apple Rust": [
        "Juniper (cedar) ped se door raho. Ye bimari usse aati hai.",
        "Rogi patte hatao.",
        "Early spring me Myclobutanil ya sulfur spray label ke hisaab se karo.",
        "Paudhe me fasla rakho taaki hawa chale.",
    ],
    "Powdery Mildew": [
        "Safed powder wale patte kaat kar phenko.",
        "Hawa aur dhoop badhao. Paudhon me fasla rakho.",
        "Pani patton par mat dalo.",
        "Neem oil ya 1 chammach baking soda + 1 liter pani + thoda sabun ka spray hafte me ek baar karo.",
        "Zyada bimari ho to Myclobutanil label ke hisaab se spray karo.",
    ],
    "Cercospora and Gray Leaf Spot": [
        "Rogi patte hatao. Fasal ke avshesh mitti me dabao.",
        "Corn me fasla aur hawa chale.",
        "Azoxystrobin ya Pyraclostrobin label ke hisaab se spray karo.",
        "Aisi variety lagao jo bimari ke liye kamzor na ho.",
    ],
    "Common Rust": [
        "Rogi patte hatao. Ye hawa se failta hai.",
        "Azoxystrobin ya Mancozeb label ke hisaab se spray karo.",
        "Sahi samay par buwai karo. Zyada nitrogen khad mat do.",
        "Fasal ke avshesh mitti me dabao.",
    ],
    "Northern Leaf Blight": [
        "Rogi patte hatao. Fasal ke avshesh mitti me dabao.",
        "Azoxystrobin ya Propiconazole label ke hisaab se spray karo.",
        "Resistant hybrid lo aur sahi fasla rakho.",
        "Fasal badal kar lagao.",
    ],
    "Esca (Black Measles)": [
        "Rogi bel aur branch kaat kar jala do.",
        "Kaatne ke baad wound paste lagao. Auzaar saaf karo.",
        "Paudhe ko paani aur khad sahi matra me do taaki takat rahe.",
        "Naya paudha bimari-free nursery se lo.",
        "Iska koi pakka ilaaj nahi hai. Rogi bel hatao.",
    ],
    "Isariopsis Leaf Spot": [
        "Rogi patte hatao.",
        "Copper ya Mancozeb spray label ke hisaab se karo.",
        "Hawa chale taaki patte jaldi sukhein.",
        "Zameen par gire patte hatao.",
    ],
    "Citrus Greening": [
        "Iska ilaaj nahi hai. Rogi ped kaat kar phenko.",
        "Bimari failane wale chhote keede (psyllid) ko neem oil se roko.",
        "Naye ped certified bimari-mukt nursery se lo.",
        "Auzaar saaf karo taaki bimari na faile.",
    ],
    "Bacterial Spot": [
        "Rogi patte aur phal hatao.",
        "Pani sirf jad ke paas do. Patte geetle mat karo.",
        "Copper oxychloride spray label ke hisaab se hafte me ek baar karo.",
        "Hawa ke liye fasla rakho.",
        "Bimari-free paudha aur saaf beej use karo.",
    ],
    "Early Blight": [
        "Rogi patte tod kar door phenko. Zameen par girne na do.",
        "Pani sirf jad ke paas subah dalo.",
        "Mancozeb (2 gram per liter pani) ya Chlorothalonil label ke hisaab se spray karo. Hafte me ek baar, 2-3 bar.",
        "2 saal tak wahi zameen me tomato ya aloo na lagao.",
        "Paudhon me fasla rakho taaki hawa chale.",
    ],
    "Late Blight": [
        "Rogi patte aur paudhe turant hatao. Door phenko ya jala do.",
        "Mancozeb ya Metalaxyl+Mancozeb label ke hisaab se 5-7 din me ek baar spray karo.",
        "Subah pani do taaki patte jaldi sukhein.",
        "Healthy beej ya aloo lo. Gire hue aloo hatao.",
        "Paudhon me fasla rakho taaki hawa chale.",
    ],
    "Leaf Mold": [
        "Rogi patte hatao.",
        "Hawa chale aur nami kam rahe. Paudhon me fasla rakho.",
        "Pani patton par mat dalo.",
        "Copper ya Chlorothalonil label ke hisaab se spray karo.",
        "Subah hawa chale taaki patte sukhein.",
    ],
    "Septoria Leaf Spot": [
        "Rogi patte hatao. Neeche wale patte pehle hatao.",
        "Gire patte aur fasal ke avshesh hatao.",
        "Pani sirf jad ke paas do.",
        "Mancozeb ya Copper label ke hisaab se spray karo.",
        "Mitti par mulch lagao taaki keet na uchle.",
    ],
    "Spider Mites or Two-spotted Spider Mite": [
        "Rogi patte hatao.",
        "Patton ke neeche tez pani se dhoyo. Subah karo.",
        "Neem oil spray label ke hisaab se hafte me ek baar karo.",
        "Zyada keede ho to miticide label ke hisaab se use karo.",
        "Sukhe mausam me paudhe ko paani do taaki dhool kam rahe.",
    ],
    "Target Spot": [
        "Rogi patte hatao.",
        "Azoxystrobin ya Chlorothalonil label ke hisaab se spray karo.",
        "Pani patton par mat dalo. Hawa chale.",
        "Fasal badal kar lagao.",
    ],
    "Yellow Leaf Curl Virus": [
        "Koi ilaaj nahi hai. Rogi paudha ukhaad kar phenko.",
        "Safed makkhi virus failati hai. Neem oil ya Imidacloprid label ke hisaab se spray karo.",
        "Khet ke paas naye rogi paudhe mat lagao.",
        "Bimari-free paudha aur resistant variety lo.",
    ],
    "Mosaic Virus": [
        "Ilaaj nahi hai. Rogi paudha hatao.",
        "Haath aur auzaar sabun ke pani se saaf karo. Chhune se virus failta hai.",
        "Tambaku (tobacco) se door raho.",
        "Resistant variety aur saaf beej use karo.",
    ],
    "Healthy": [
        "Paudha swasth hai. Koi dawa ki zaroorat nahi.",
        "Pani, dhoop, aur khad niyam se do.",
        "Hafte me ek baar patte check karo.",
        "Naye paudhe ko pehle 2 hafte alag rakho.",
    ],
}

def _image_mime(image_bytes):
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            fmt = (img.format or "").upper()
    except Exception:
        return "image/jpeg"
    return {
        "JPEG": "image/jpeg",
        "PNG": "image/png",
        "WEBP": "image/webp",
        "GIF": "image/gif",
        "BMP": "image/bmp",
    }.get(fmt, "image/jpeg")


def _gemini_identify(image_bytes, hints):
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return None

    hint_text = ", ".join(h for h in hints if h) or "none"
    prompt = VISION_PROMPT.format(hints=hint_text)
    payload = {
        "contents": [{
            "role": "user",
            "parts": [
                {"text": prompt},
                {"inline_data": {
                    "mime_type": _image_mime(image_bytes),
                    "data": base64.b64encode(image_bytes).decode("ascii"),
                }},
            ],
        }],
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": 1024,
            "responseMimeType": "application/json",
        },
    }

    try:
        response = requests.post(
            GEMINI_URL,
            headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
            json=payload,
            timeout=30,
        )
        if response.status_code != 200:
            return None
        text = response.json()["candidates"][0]["content"]["parts"][0]["text"]
    except Exception:
        return None

    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:]
        text = text.strip()
    try:
        data = json.loads(text)
    except Exception:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end <= start:
            return None
        try:
            data = json.loads(text[start:end + 1])
        except Exception:
            return None
    if not isinstance(data, dict):
        return None

    plant = str(data.get("plant_name") or "").strip()
    disease = str(data.get("disease") or "").strip()
    if not plant or not disease:
        return None

    try:
        confidence = float(data.get("confidence", 0))
    except Exception:
        confidence = 0.0
    if 0 < confidence <= 1:
        confidence *= 100
    confidence = round(max(0.0, min(100.0, confidence)), 2)

    solution = data.get("solution")
    if isinstance(solution, list):
        steps = [str(s).strip() for s in solution if str(s).strip()][:6]
    else:
        steps = []

    return {
        "plant_name": plant,
        "disease": disease,
        "confidence": confidence,
        "solution": steps,
    }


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
    file = request.files.get("image")
    if file is None or file.filename == "":
        return jsonify({"error": "No image uploaded. Send an image file in the 'image' field."}), 400

    image_bytes = file.read()
    if not image_bytes:
        return jsonify({"error": "Empty image file."}), 400

    plant = disease = confidence = None
    hints = []
    model_error = None

    ai_result = _gemini_identify(image_bytes, hints)
    solution = []
    if ai_result:
        plant = ai_result["plant_name"]
        disease = ai_result["disease"]
        confidence = ai_result["confidence"]
        solution = ai_result["solution"]
    else:
        try:
            plant, disease, confidence, hints = predict_details(image_bytes)
        except Exception as exc:
            model_error = str(exc)

    if not plant or not disease:
        detail = model_error or "model returned no result"
        return jsonify({"error": f"Prediction failed: {detail}"}), 502

    if not solution:
        solution = SOLUTIONS.get(disease, GENERIC_SOLUTION)

    return jsonify({
        "plant_name": plant,
        "disease": disease,
        "confidence": confidence,
        "solution": solution,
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

    system_text = (
        "You are FloraBot, a friendly plant doctor and farming helper. "
        "Reply in the same language the user writes in (Hindi, Hinglish, or English). "
        "Give a clear, helpful answer with short sentences and simple steps. "
        "Use common words, avoid heavy jargon, and keep the tone warm and practical. "
        "For plant problems, cover likely cause, treatment steps, and prevention tips. "
        "If the question is unrelated to plants, still answer it briefly and helpfully. "
        "Remember the earlier messages in this chat and do not repeat yourself."
    )

    contents = []
    history = data.get("history")
    if isinstance(history, list):
        for item in history[-12:]:
            if not isinstance(item, dict):
                continue
            role = item.get("role")
            text = item.get("text")
            if role in ("user", "model") and isinstance(text, str) and text.strip():
                contents.append({"role": role, "parts": [{"text": text}]})
    contents.append({"role": "user", "parts": [{"text": user_message}]})

    payload = {
        "system_instruction": {"parts": [{"text": system_text}]},
        "contents": contents,
        "generationConfig": {"temperature": 0.7, "maxOutputTokens": 1024}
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

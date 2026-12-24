from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import os
import requests
from model import predict_image

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent"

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

    try:
        plant, disease, confidence = predict_image(file)
    except Exception as exc:
        return jsonify({"error": f"Prediction failed: {exc}"}), 502

    return jsonify({
        "plant_name": plant,
        "disease": disease,
        "confidence": confidence,
        "solution": SOLUTIONS.get(disease, GENERIC_SOLUTION)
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

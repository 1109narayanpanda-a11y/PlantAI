import requests
import os

HF_API_URL = "https://router.huggingface.co/hf-inference/models/linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification"

PLANTS = [
    "Apple", "Blueberry", "Cherry", "Corn", "Grape", "Orange", "Peach",
    "Pepper", "Potato", "Raspberry", "Soybean", "Squash", "Strawberry", "Tomato"
]


def split_label(label):
    text = label.replace("(Maize)", "").replace("Bell Pepper", "Pepper").strip()
    text = " ".join(text.split())

    plant = "Unknown"
    for name in PLANTS:
        if name.lower() in text.lower():
            plant = name
            break

    disease = text
    if plant != "Unknown" and disease.lower().startswith(plant.lower()):
        disease = disease[len(plant):].strip()
    if disease.lower().startswith("with "):
        disease = disease[5:].strip()
    if not disease or text.lower().startswith("healthy"):
        disease = "Healthy"

    return plant, disease


def predict_image(file):
    token = (os.environ.get("HF_TOKEN") or "").strip()
    if not token:
        raise Exception("HF_TOKEN is missing on the server.")

    headers = {
        "Authorization": f"Bearer {token}"
    }

    image_bytes = file.read()

    response = requests.post(
        HF_API_URL,
        headers=headers,
        data=image_bytes,
        timeout=60
    )

    result = response.json()

    if isinstance(result, dict) and "error" in result:
        raise Exception(result["error"])
    if not isinstance(result, list) or not result:
        raise Exception("Unexpected response from Hugging Face.")

    top = result[0]

    label = top["label"]
    confidence = round(top["score"] * 100, 2)

    plant, disease = split_label(label)

    return plant, disease, confidence

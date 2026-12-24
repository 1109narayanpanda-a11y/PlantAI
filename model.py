import io
import json
import os

import numpy as np
import onnxruntime as ort
import requests
from PIL import Image

MODEL_BASE = "https://huggingface.co/onnx-community/mobilenet_v2_1.0_224-plant-disease-identification-ONNX/resolve/main"
CACHE_DIR = "/tmp/plantai-model"

PLANTS = [
    "Apple", "Blueberry", "Cherry", "Corn", "Grape", "Orange", "Peach",
    "Pepper", "Potato", "Raspberry", "Soybean", "Squash", "Strawberry", "Tomato"
]

_session = None
_labels = None


def _download(filename, url):
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, filename)
    if not os.path.exists(path):
        response = requests.get(url, timeout=120)
        response.raise_for_status()
        with open(path, "wb") as f:
            f.write(response.content)
    return path


def _load():
    global _session, _labels
    if _session is None:
        model_path = _download("model.onnx", MODEL_BASE + "/onnx/model.onnx")
        config_path = _download("config.json", MODEL_BASE + "/config.json")
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)
        _labels = {int(k): v for k, v in config["id2label"].items()}
        _session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    return _session, _labels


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


def _prepare(image_bytes):
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    width, height = image.size
    scale = 256 / min(width, height)
    new_size = (round(width * scale), round(height * scale))
    image = image.resize(new_size, Image.BICUBIC)

    left = (image.width - 224) // 2
    top = (image.height - 224) // 2
    image = image.crop((left, top, left + 224, top + 224))

    arr = np.asarray(image, dtype=np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    arr = arr.transpose(2, 0, 1)
    return arr[None, ...]


def predict_details(image_bytes):
    if not image_bytes:
        raise Exception("Empty image file.")

    session, labels = _load()

    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: _prepare(image_bytes)})
    logits = outputs[0][0]

    exp = np.exp(logits - np.max(logits))
    probs = exp / exp.sum()
    order = np.argsort(probs)[::-1][:3]
    top_index = int(order[0])

    label = labels.get(top_index, str(top_index))
    confidence = round(float(probs[top_index]) * 100, 2)

    plant, disease = split_label(label)
    hints = [labels.get(int(i), "") for i in order]

    return plant, disease, confidence, hints


def predict_image(file):
    return predict_details(file.read())[:3]

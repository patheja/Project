# infer.py
import torch
import numpy as np
from transformers import AutoModelForSequenceClassification
from shared import tokenizer, id2label, LABELS

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_PATH = "artifacts/global_server_final.pt"

model = AutoModelForSequenceClassification.from_pretrained("prajjwal1/bert-tiny", num_labels=len(LABELS))
state = torch.load(MODEL_PATH, map_location=DEVICE)
model.load_state_dict(state)
model.to(DEVICE)
model.eval()

ACTION_MAP = {
    "normal": "SAFE — No immediate action.",
    "early_wear": "WARNING — schedule preventive inspection soon.",
    "overheating": "CRITICAL — Immediate maintenance (overheating).",
    "vibration_anomaly": "CRITICAL — Immediate maintenance (vibration).",
    "spark_noise": "WARNING — inspect sparks and electrical path.",
    "electrode_wear": "CRITICAL — Replace electrode / immediate maintenance."
}

def predict(text):
    enc = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=96)
    enc = {k: v.to(DEVICE) for k, v in enc.items()}
    with torch.no_grad():
        out = model(**enc)
        probs = torch.softmax(out.logits, dim=-1).cpu().numpy()[0]
    idx = int(np.argmax(probs))
    label = id2label[idx]
    return label, probs

if __name__ == "__main__":
    tests = [
        "Grip is weak, temperature is high, vibration is stable",
        "Grip is strong, temp normal, vibration unstable with spikes",
        "Temperature rising rapidly, max=610C, duration_over_80=60s",
        "vibration avg=4.2g peaks=7 freq=150Hz high_harmonics=3",
        "pressure readings avg=23.4psi std=0.5 spike=0 count_spike_ms=0"
    ]
    for t in tests:
        label, probs = predict(t)
        print("Input:", t)
        print(" → Predicted label:", label)
        print(" → Probs:", probs)
        print(" → Action:", ACTION_MAP.get(label))
        print("---")

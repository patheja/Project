# server_module.py
import os
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification
from shared import LABELS, average_param_dicts, set_trainable_param_numpy_dict, get_trainable_param_numpy_dict

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

class Server:
    def __init__(self):
        self.model = AutoModelForSequenceClassification.from_pretrained("prajjwal1/bert-tiny", num_labels=len(LABELS))
        self.model.to(DEVICE)

    def aggregate_client_param_dicts(self, list_of_param_dicts):
        """
        list_of_param_dicts: list where each item is dict {name: np.array} of trainable params
        Compute average across dicts and set into self.model (only for those trainable keys).
        """
        if len(list_of_param_dicts) == 0:
            return
        avg = average_param_dicts(list_of_param_dicts)
        set_trainable_param_numpy_dict(self.model, avg)
        print("[Server] Aggregated and set averaged trainable parameters.")

    def get_trainable_params(self):
        return get_trainable_param_numpy_dict(self.model)

    def save_model(self, path="artifacts/global_server_final.pt"):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save(self.model.state_dict(), path)
        print(f"[Server] Saved global model to {path}")

    def load_model(self, path="artifacts/global_server_final.pt"):
        import torch
        self.model.load_state_dict(torch.load(path, map_location="cpu"))
        self.model.to(DEVICE)
        self.model.eval()
        print(f"[Server] Loaded model from {path}")

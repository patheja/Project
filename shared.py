# shared.py
import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer
import pandas as pd

LABELS = ["normal", "early_wear", "overheating", "vibration_anomaly", "spark_noise", "electrode_wear"]
label2id = {l: i for i, l in enumerate(LABELS)}
id2label = {i: l for l, i in label2id.items()}

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

class TextDataset(Dataset):
    def __init__(self, df: pd.DataFrame, max_len: int = 96):
        assert {"id","timestamp_start","timestamp_end","client_sensor","text","label"}.issubset(set(df.columns))
        self.texts = df["text"].astype(str).tolist()
        self.labels = [label2id[l] for l in df["label"].tolist()]
        self.max_len = max_len

    def __len__(self): return len(self.labels)

    def __getitem__(self, idx):
        txt = self.texts[idx]
        enc = tokenizer(txt, padding="max_length", truncation=True, max_length=self.max_len, return_tensors="pt")
        return enc["input_ids"].squeeze(0), enc["attention_mask"].squeeze(0), torch.tensor(self.labels[idx], dtype=torch.long)

# -------------------------
# Trainable-parameter helpers
# -------------------------
def get_trainable_param_numpy_dict(model):
    """
    Return a dict {name: numpy_array} for all parameters where param.requires_grad == True
    The names are the same as in model.state_dict().
    """
    d = {}
    state = model.state_dict()
    for name, tensor in state.items():
        # find corresponding parameter to check requires_grad
        # state contains all params & buffers; we check model.named_parameters()
        # fallback: if name present in named_parameters, use requires_grad flag
        param = dict(model.named_parameters()).get(name, None)
        if param is not None and param.requires_grad:
            d[name] = tensor.detach().cpu().numpy().copy()
    return d

def set_trainable_param_numpy_dict(model, params_dict):
    """
    Set parameters in model from params_dict where keys are param names (state_dict keys)
    Only sets keys that exist in model.state_dict().
    """
    sd = model.state_dict()
    for name, arr in params_dict.items():
        if name not in sd:
            raise KeyError(f"Parameter {name} not in model.state_dict()")
        tensor = torch.tensor(arr, dtype=sd[name].dtype, device=sd[name].device)
        sd[name].copy_(tensor)
    model.load_state_dict(sd)

def average_param_dicts(list_of_param_dicts):
    """
    Given a list of dicts [{name: np.array}], compute elementwise mean for each name.
    Assumes all dicts have the same set of keys and matching shapes.
    Returns a single dict {name: mean_numpy_array}.
    """
    if len(list_of_param_dicts) == 0:
        return {}
    keys = list_of_param_dicts[0].keys()
    avg = {}
    for k in keys:
        stacked = np.stack([d[k] for d in list_of_param_dicts], axis=0)
        avg[k] = stacked.mean(axis=0)
    return avg

# client_module.py
import os
import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from transformers import AutoModelForSequenceClassification
from shared import TextDataset, get_trainable_param_numpy_dict, set_trainable_param_numpy_dict, LABELS

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

class Client:
    def __init__(self, client_id: int, sensor: str, df_or_path,
                 local_epochs: int = 3, batch_size: int = 16,
                 lr_head: float = 3e-4, lr_encoder: float = 5e-5,
                 unfreeze_last_n_layers: int = 1, seed: int = 42):
        self.client_id = client_id
        self.sensor = sensor
        self.local_epochs = local_epochs
        self.batch_size = batch_size
        self.lr_head = lr_head
        self.lr_encoder = lr_encoder
        self.unfreeze_last_n_layers = unfreeze_last_n_layers

        # load df
        if isinstance(df_or_path, str):
            if not os.path.exists(df_or_path):
                raise FileNotFoundError(df_or_path)
            df = pd.read_excel(df_or_path)
        else:
            df = df_or_path

        df_sensor = df[df["client_sensor"] == sensor].reset_index(drop=True)
        if len(df_sensor) < 10:
            raise ValueError(f"Not enough rows for sensor {sensor}")

        ds = TextDataset(df_sensor)
        n_val = max(1, int(0.15 * len(ds)))
        self.train_ds, self.val_ds = random_split(ds, [len(ds) - n_val, n_val], generator=torch.Generator().manual_seed(seed))
        self.train_loader = DataLoader(self.train_ds, batch_size=self.batch_size, shuffle=True)
        self.val_loader = DataLoader(self.val_ds, batch_size=self.batch_size, shuffle=False)

        # model (tiny)
        self.model = AutoModelForSequenceClassification.from_pretrained("prajjwal1/bert-tiny", num_labels=len(LABELS))
        self.model.to(DEVICE)

        # Freeze then unfreeze last N encoder layers (if present)
        self._freeze_encoder_then_unfreeze_last_n(self.unfreeze_last_n_layers)

    def _freeze_encoder_then_unfreeze_last_n(self, n):
        encoder = getattr(self.model, "bert", None) or getattr(self.model, "distilbert", None)
        if encoder is None:
            return
        for p in encoder.parameters():
            p.requires_grad = False
        # try to find layer lists
        layers = None
        if hasattr(encoder, "encoder") and hasattr(encoder.encoder, "layer"):
            layers = encoder.encoder.layer
        elif hasattr(encoder, "layer"):
            layers = encoder.layer
        elif hasattr(encoder, "transformer") and hasattr(encoder.transformer, "layer"):
            layers = encoder.transformer.layer
        if layers is not None:
            total = len(layers)
            n_use = min(total, n)
            for layer in layers[total - n_use:]:
                for p in layer.parameters():
                    p.requires_grad = True
            print(f"[Client {self.client_id}:{self.sensor}] Unfroze last {n_use}/{total} encoder layers.")
        else:
            # fallback: unfreeze classifier only (already trainable)
            print(f"[Client {self.client_id}:{self.sensor}] No encoder layer list found; left encoder frozen.")

    def _get_optimizer(self):
        encoder_params = []
        head_params = []
        for name, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            if "classifier" in name:
                head_params.append(p)
            else:
                encoder_params.append(p)
        param_groups = []
        if encoder_params:
            param_groups.append({"params": encoder_params, "lr": self.lr_encoder})
        if head_params:
            param_groups.append({"params": head_params, "lr": self.lr_head})
        optim = torch.optim.AdamW(param_groups, weight_decay=1e-2)
        return optim

    def _eval_val(self):
        self.model.eval()
        total_loss = 0.0; total_correct = 0; total = 0
        loss_fn = torch.nn.CrossEntropyLoss()
        with torch.no_grad():
            for input_ids, attn_mask, labels in self.val_loader:
                input_ids = input_ids.to(DEVICE); attn_mask = attn_mask.to(DEVICE); labels = labels.to(DEVICE)
                out = self.model(input_ids=input_ids, attention_mask=attn_mask)
                logits = out.logits
                loss = loss_fn(logits, labels)
                total_loss += float(loss.item())
                preds = logits.argmax(dim=-1)
                total_correct += (preds == labels).sum().item()
                total += labels.size(0)
        avg_loss = total_loss / max(1, len(self.val_loader))
        acc = total_correct / max(1, total)
        return avg_loss, acc

    def local_train(self, epochs: int = None):
        if epochs is None: epochs = self.local_epochs
        optimizer = self._get_optimizer()
        for ep in range(epochs):
            self.model.train()
            total = 0.0; nb = 0
            for input_ids, attn_mask, labels in self.train_loader:
                input_ids = input_ids.to(DEVICE); attn_mask = attn_mask.to(DEVICE); labels = labels.to(DEVICE)
                optimizer.zero_grad()
                out = self.model(input_ids=input_ids, attention_mask=attn_mask, labels=labels)
                loss = out.loss
                loss.backward()
                optimizer.step()
                total += float(loss.item()); nb += 1
            val_loss, val_acc = self._eval_val()
            print(f"[Client {self.client_id}:{self.sensor}] ep {ep+1}/{epochs} train_loss={total/max(1,nb):.4f} val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

    def get_trainable_params(self):
        return get_trainable_param_numpy_dict(self.model)

    def set_trainable_params(self, params_dict):
        set_trainable_param_numpy_dict(self.model, params_dict)

    def save_head(self, path):
        np.savez_compressed(path, **self.get_trainable_params())

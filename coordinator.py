# coordinator.py
import os
from dataset_generator import generate_structured_dataset
from client_module import Client
from server_module import Server
from shared import TextDataset, LABELS, id2label
import pandas as pd

# Config
DATA_PATH = "structured_sensor_logs.xlsx"
N_PER_SENSOR_LABEL = 400
ROUNDS = 8
CLIENT_LOCAL_EPOCHS = 3
CLIENT_BATCH = 16
UNFREEZE_LAST_N = 1

# Prepare data
if not os.path.exists(DATA_PATH):
    print("Generating dataset...")
    generate_structured_dataset(out_path=DATA_PATH, n_per_sensor_per_label=N_PER_SENSOR_LABEL)

df_all = pd.read_excel(DATA_PATH)

# Split global test set (~10%)
from sklearn.model_selection import train_test_split
train_idx, test_idx = train_test_split(df_all.index, test_size=0.10, stratify=df_all["label"], random_state=42)
df_train = df_all.loc[train_idx].reset_index(drop=True)
df_test = df_all.loc[test_idx].reset_index(drop=True)
print(f"Train rows: {len(df_train)}, Test rows: {len(df_test)}")

# Create server + clients
server = Server()
clients = [
    Client(1, "pressure", df_train, local_epochs=CLIENT_LOCAL_EPOCHS, batch_size=CLIENT_BATCH, unfreeze_last_n_layers=UNFREEZE_LAST_N),
    Client(2, "vibration", df_train, local_epochs=CLIENT_LOCAL_EPOCHS, batch_size=CLIENT_BATCH, unfreeze_last_n_layers=UNFREEZE_LAST_N),
    Client(3, "temperature", df_train, local_epochs=CLIENT_LOCAL_EPOCHS, batch_size=CLIENT_BATCH, unfreeze_last_n_layers=UNFREEZE_LAST_N),
]

# Evaluation helper
import torch
from torch.utils.data import DataLoader
def evaluate_global(server, df_test, batch_size=64):
    from transformers import AutoModelForSequenceClassification
    model = AutoModelForSequenceClassification.from_pretrained("prajjwal1/bert-tiny", num_labels=len(LABELS))
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    # set trainable params from server into model (so model has same trainable weights)
    params = server.get_trainable_params()
    from shared import set_trainable_param_numpy_dict
    set_trainable_param_numpy_dict(model, params)
    model.eval()

    ds = TextDataset(df_test)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    total = 0; correct = 0
    import numpy as np
    per_class_total = np.zeros(len(LABELS), dtype=int)
    per_class_correct = np.zeros(len(LABELS), dtype=int)
    with torch.no_grad():
        for input_ids, attn_mask, labels in loader:
            input_ids = input_ids.to("cuda" if torch.cuda.is_available() else "cpu")
            attn_mask = attn_mask.to("cuda" if torch.cuda.is_available() else "cpu")
            labels = labels.to("cuda" if torch.cuda.is_available() else "cpu")
            out = model(input_ids=input_ids, attention_mask=attn_mask)
            preds = out.logits.argmax(dim=-1)
            total += labels.size(0)
            correct += (preds == labels).sum().item()
            for t, p in zip(labels.cpu().numpy(), preds.cpu().numpy()):
                per_class_total[t] += 1
                if t == p:
                    per_class_correct[t] += 1
    acc = correct / max(1, total)
    per_class_acc = {id2label[i]: (per_class_correct[i] / per_class_total[i] if per_class_total[i] else 0.0) for i in range(len(LABELS))}
    return acc, per_class_acc

# Federated rounds
os.makedirs("artifacts", exist_ok=True)
for r in range(1, ROUNDS+1):
    print(f"\n=== FED ROUND {r}/{ROUNDS} ===")
    # warm-start clients with server's current trainable params
    current = server.get_trainable_params()
    for c in clients:
        c.set_trainable_params(current)

    client_param_dicts = []
    for c in clients:
        print(f"[Coordinator] Client {c.client_id} ({c.sensor}) training local...")
        c.local_train()
        client_param_dicts.append(c.get_trainable_params())

    # server aggregates trainable params
    server.aggregate_client_param_dicts(client_param_dicts)

    # distribute averaged params back to clients
    averaged = server.get_trainable_params()
    for c in clients:
        c.set_trainable_params(averaged)

    # evaluate global on held-out test
    acc, per_class_acc = evaluate_global(server, df_test)
    print(f"[Coordinator] Global test acc after round {r}: {acc:.4f}")
    for cls, v in per_class_acc.items():
        print(f"  {cls}: {v:.3f}")

# Save final model state_dict (full model)
server.save_model("artifacts/global_server_final.pt")
# save final client trainable param dicts (optional)
for c in clients:
    import numpy as np
    np.savez_compressed(f"artifacts/client_{c.sensor}_final.npz", **c.get_trainable_params())

print("Federated training finished.")

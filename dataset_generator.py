# dataset_generator.py
import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

SENSORS = ["pressure", "vibration", "temperature"]
LABELS = ["normal", "early_wear", "overheating", "vibration_anomaly", "spark_noise", "electrode_wear"]

def make_pressure_text(stats):
    return f"pressure readings avg={stats['avg']:.2f}psi std={stats['std']:.2f} spike={stats.get('spike',0)} count_spike_ms={stats.get('count_spike_ms',0)}"

def make_vibration_text(stats):
    return f"vibration avg={stats['avg']:.3f}g std={stats['std']:.3f} peaks={stats.get('peaks',0)} freq={stats.get('freq',0)}Hz high_harmonics={stats.get('high_harmonics',0)}"

def make_temperature_text(stats):
    return f"temp avg={stats['avg']:.1f}C max={stats.get('max',stats['avg']):.1f} trend={stats.get('trend','flat')} duration_over_80={int(stats.get('duration_over_80',0))}s"

def generate_structured_dataset(out_path="structured_sensor_logs.xlsx", n_per_sensor_per_label=400, window_seconds=5):
    """
    Generate balanced, shuffled dataset for pressure/vibration/temperature sensors and labels.
    n_per_sensor_per_label: how many samples per (sensor,label) pair. Total rows = 3 * len(LABELS) * n_per_sensor_per_label
    """
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    rows = []
    idx = 0
    rng = np.random.default_rng(12345)
    start_time = datetime(2025,8,27,12,0,0)

    for sensor in SENSORS:
        for label in LABELS:
            for _ in range(n_per_sensor_per_label):
                ts_start = start_time + timedelta(seconds=window_seconds * idx)
                ts_end = ts_start + timedelta(seconds=window_seconds)
                if sensor == "pressure":
                    if label == "normal":
                        stats = {"avg": rng.normal(60,5), "std": abs(rng.normal(0.6,0.3))}
                    elif label == "early_wear":
                        stats = {"avg": rng.normal(30,5), "std": abs(rng.normal(1.0,0.5)), "spike":1, "count_spike_ms":rng.integers(10,120)}
                    elif label == "electrode_wear":
                        stats = {"avg": rng.normal(22,7), "std": abs(rng.normal(1.5,0.8)), "spike":2, "count_spike_ms":rng.integers(80,300)}
                    else:
                        stats = {"avg": rng.normal(50,10), "std": abs(rng.normal(1.0,0.7))}
                    text = make_pressure_text(stats)
                elif sensor == "vibration":
                    if label == "normal":
                        stats = {"avg": rng.normal(0.12,0.05), "std": abs(rng.normal(0.03,0.02)), "peaks":rng.integers(0,2), "freq":rng.integers(20,80)}
                    elif label == "early_wear":
                        stats = {"avg": rng.uniform(1.2,2.9), "std": abs(rng.normal(0.12,0.06)), "peaks":rng.integers(1,5), "freq":rng.integers(40,120)}
                    elif label == "vibration_anomaly":
                        stats = {"avg": rng.uniform(3.2,6.0), "std": abs(rng.normal(0.2,0.12)), "peaks":rng.integers(3,10), "freq":rng.integers(80,180)}
                    elif label == "electrode_wear":
                        stats = {"avg": rng.uniform(4.0,6.0), "std": abs(rng.normal(0.3,0.15)), "peaks":rng.integers(4,12), "freq":rng.integers(100,220)}
                    else:
                        stats = {"avg": rng.normal(0.25,0.12), "std": abs(rng.normal(0.05,0.03)), "peaks":rng.integers(0,3), "freq":rng.integers(20,120)}
                    text = make_vibration_text(stats)
                else:  # temperature
                    if label == "normal":
                        stats = {"avg": rng.normal(60,6), "max": rng.normal(70,4), "trend":"flat", "duration_over_80":0}
                    elif label == "overheating":
                        stats = {"avg": rng.uniform(520,650), "max": rng.uniform(540,700), "trend":"up10C/min", "duration_over_80":rng.integers(10,200)}
                    elif label == "early_wear":
                        stats = {"avg": rng.uniform(85,120), "max": rng.uniform(95,150), "trend":"up2C/min", "duration_over_80":rng.integers(1,40)}
                    elif label == "electrode_wear":
                        stats = {"avg": rng.uniform(150,300), "max": rng.uniform(180,350), "trend":"up20C/min", "duration_over_80":rng.integers(30,400)}
                    else:
                        stats = {"avg": rng.normal(70,12), "max": rng.normal(85,10), "trend":"flat", "duration_over_80":rng.integers(0,30)}
                    text = make_temperature_text(stats)

                # small random chance to mark electrode_wear across sensors
                label_use = label
                if rng.random() < 0.005:
                    label_use = "electrode_wear"
                    text += " [combined anomalies]"

                rows.append({
                    "id": idx+1,
                    "timestamp_start": ts_start.isoformat(),
                    "timestamp_end": ts_end.isoformat(),
                    "client_sensor": sensor,
                    "text": text,
                    "label": label_use
                })
                idx += 1

    df = pd.DataFrame(rows)
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    df.to_excel(out_path, index=False)
    print(f"Generated dataset at {out_path} with {len(df)} rows.")
    return df

if __name__ == "__main__":
    generate_structured_dataset(out_path="structured_sensor_logs.xlsx", n_per_sensor_per_label=400)

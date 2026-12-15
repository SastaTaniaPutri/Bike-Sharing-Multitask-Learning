"""Membuat ulang grafik loss dari file CSV riwayat training.
Tidak melakukan training ulang model.
Jalankan dari folder ini dengan: python buat_grafik_training.py
"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent

PLOT_CONFIG = [
    (
        "Riwayat_Training_Loss_Bike_Sharing.csv",
        "Grafik_Training_Loss_Bike_Sharing.png",
        "Training Loss dan Validation Loss - Multitask Learning Awal",
    ),
    (
        "Riwayat_Training_Dropout_Seed42.csv",
        "Grafik_Training_Dropout_Seed42.png",
        "Training Loss dan Validation Loss - Dropout Seed 42",
    ),
]

for csv_name, image_name, title in PLOT_CONFIG:
    csv_path = BASE_DIR / csv_name
    if not csv_path.exists():
        raise FileNotFoundError(f"File tidak ditemukan: {csv_path}")

    data = pd.read_csv(csv_path)
    required = {"Epoch", "Training Loss", "Validation Loss"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Kolom CSV {csv_name} tidak lengkap: {sorted(missing)}")

    plt.figure(figsize=(10, 5))
    plt.plot(data["Epoch"], data["Training Loss"], label="Training Loss")
    plt.plot(data["Epoch"], data["Validation Loss"], label="Validation Loss")
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel("Loss (MSE)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    output_path = BASE_DIR / image_name
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Grafik berhasil disimpan: {output_path.name}")

BIKEFLOW - GRAFIK TRAINING UNTUK DOKUMENTASI LAPORAN

Isi folder:
1. Grafik_Training_Loss_Bike_Sharing.png
   Grafik training loss dan validation loss untuk model Multitask Learning awal.
   Gunakan sebagai Gambar 4.4 pada BAB IV (training model utama).

2. Grafik_Training_Dropout_Seed42.png
   Grafik training loss dan validation loss untuk eksperimen Dropout dengan seed 42.
   Gunakan sebagai gambar tambahan pada subbab hasil eksperimen/optimasi BAB IV.

3. Riwayat_Training_Loss_Bike_Sharing.csv
   Data epoch (100 baris) yang digunakan untuk membuat grafik model awal.

4. Riwayat_Training_Dropout_Seed42.csv
   Data epoch (100 baris) yang digunakan untuk membuat grafik eksperimen Dropout Seed 42.

5. buat_grafik_training.py
   Script untuk membuat ulang kedua PNG dari file CSV tanpa melatih ulang model.

CARA PAKAI:
- Salin folder ini ke dalam folder project Bike_Sharing_Multitask.
- Pastikan Python dan pandas serta matplotlib tersedia.
- Buka CMD di folder BIKEFLOW_Grafik_Training.
- Jalankan: python buat_grafik_training.py

CATATAN:
Grafik ini merupakan dokumentasi hasil training di BAB IV, bukan bagian wajib dari aplikasi Streamlit.
Model, scaler, dan proses prediksi tidak perlu diubah.

BIKEFLOW - Grafik Evaluasi Model

Isi folder:
1. Grafik_Aktual_vs_Prediksi_Casual_Registered.png
   Output visualisasi pada cell 17 notebook ML_2x2.ipynb.
2. Grafik_Perbandingan_R2_Multitask_vs_SingleTask.png
   Output visualisasi pada cell 22 notebook ML_2x2.ipynb.

Catatan penyimpanan:
- Kedua grafik ini tersimpan sebagai output gambar yang tertanam di notebook ML_2x2.ipynb.
- Kode pada kedua cell menggunakan plt.show(), tetapi tidak menggunakan plt.savefig().
  Karena itu, sebelumnya belum ada file PNG terpisah yang dihasilkan otomatis.
- File PNG di folder ini diekstrak dari output notebook yang tersimpan, bukan dibuat dari angka atau data baru.
- File sumber berupa array aktual/prediksi tidak ikut disimpan sebagai CSV pada paket ini.

Jika menjalankan ulang cell visualisasi di Colab, tambahkan baris berikut tepat sebelum plt.show():

plt.savefig("nama_file_grafik.png", dpi=300, bbox_inches="tight")

Simpan paket ini di dalam folder project, misalnya pada subfolder: hasil_eksperimen/grafik_evaluasi.

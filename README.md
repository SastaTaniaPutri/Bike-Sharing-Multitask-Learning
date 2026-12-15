

\# BIKEFLOW – Bike Sharing Multitask Learning



\## Deskripsi Proyek



BIKEFLOW merupakan aplikasi prediksi jumlah penyewaan sepeda yang bertujuan untuk memperkirakan jumlah pengguna kasual (casual) dan pengguna terdaftar (registered) secara bersamaan.



Proyek ini menggunakan dataset Bike Sharing dari UCI Machine Learning Repository. Model dikembangkan menggunakan pendekatan Multitask Learning sehingga dapat mempelajari dua target prediksi dalam satu arsitektur jaringan saraf.



\## Metode yang Digunakan



Metode utama yang digunakan adalah \*\*Multitask Learning dengan pendekatan Hard Parameter Sharing\*\*, yang diimplementasikan menggunakan Artificial Neural Network (ANN).



Model memiliki dua lapisan tersembunyi bersama (\*shared layers\*) dan dua lapisan keluaran, yaitu:

\- Output pertama untuk memprediksi jumlah pengguna kasual.

\- Output kedua untuk memprediksi jumlah pengguna terdaftar.



\### Fitur Model



Model menggunakan 12 fitur sebagai variabel masukan:

\- Season

\- Year

\- Month

\- Hour

\- Holiday

\- Weekday

\- Workingday

\- Weathersit

\- Temperature

\- Feeling Temperature

\- Humidity

\- Windspeed



Target prediksi:

\- Casual

\- Registered



\## Struktur Folder



```text

Bike\_Sharing\_Multitask/

├── .gitignore

├── README.md

├── requirements.txt

├── app.py

├── assets/

├── data/

│   ├── hour.csv

│   └── hour\_cleaned.csv

├── models/

│   ├── fitur\_model.json

│   ├── model\_multitask\_bike\_sharing.keras

│   ├── scaler\_X.pkl

│   └── scaler\_y.pkl

├── notebooks/

│   └── ML\_2x2.ipynb

├── BIKEFLOW\_Grafik\_Evaluasi/

└── BIKEFLOW\_Grafik\_Training/

```



\## Teknologi yang Digunakan



\- Python

\- TensorFlow / Keras

\- Streamlit

\- Pandas

\- NumPy

\- Scikit-learn

\- Matplotlib



\## Instalasi dan Menjalankan Aplikasi



\### 1. Clone repository



```bash

git clone https://github.com/USERNAME/Bike-Sharing-Multitask-Learning.git

```



Ganti `USERNAME` dengan username GitHub pemilik repository.



\### 2. Masuk ke folder proyek



```bash

cd Bike-Sharing-Multitask-Learning

```



\### 3. Buat virtual environment



```bash

py -3.11 -m venv .venv

```



\### 4. Aktifkan virtual environment



Untuk Windows:



```bash

.venv\\Scripts\\activate

```



\### 5. Instal library yang dibutuhkan



```bash

python -m pip install -r requirements.txt

```



\### 6. Jalankan aplikasi



```bash

streamlit run app.py

```



Setelah berhasil dijalankan, aplikasi dapat dibuka melalui alamat lokal yang ditampilkan di terminal Streamlit.



\## Fitur Aplikasi



Aplikasi BIKEFLOW memiliki beberapa halaman utama:



1\. \*\*Beranda\*\* – Menampilkan informasi umum dan gambaran proyek.

2\. \*\*Prediksi\*\* – Memasukkan kondisi penyewaan sepeda untuk memperoleh prediksi pengguna kasual dan terdaftar.

3\. \*\*Evaluasi Model\*\* – Menampilkan hasil evaluasi kinerja model.

4\. \*\*Tentang\*\* – Menampilkan informasi mengenai proyek dan metode yang digunakan.



\## Dataset



Dataset yang digunakan adalah Bike Sharing Dataset dari UCI Machine Learning Repository.



Sumber: https://archive.ics.uci.edu/dataset/275/bike-sharing-dataset



\## Tujuan Proyek



Proyek ini dibuat untuk menerapkan konsep Multitask Learning dalam permasalahan regresi, khususnya untuk memprediksi dua jenis pengguna penyewaan sepeda secara bersamaan melalui satu model pembelajaran mesin.



